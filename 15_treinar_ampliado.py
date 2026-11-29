"""Etapa 11 — troca do método de classificação.

Executar no VS Code: python 15_treinar_ampliado.py
Usa dados/evasao_nacional.csv.gz e dados/nacional_integrado.csv.gz.

POR QUE TROCAR. Os três algoritmos das etapas anteriores não são adequados ao
problema, e o diagnóstico é verificável nos modelos salvos da Etapa 10:

- A Árvore de Decisão produz apenas 72 probabilidades distintas para as 3.873
  escolas de teste, porque toda escola que cai na mesma folha recebe o mesmo
  valor. Com min_samples_leaf=150, 173 das 200 escolas do topo da lista ficam
  empatadas no valor de corte, e a ordem final sai do desempate arbitrário em
  vez do modelo. Para quem precisa de uma lista de prioridade, isso é fatal, e
  explica a precisão de 0,3950 no topo contra 0,5600 do KNN.
- O Naive Bayes Gaussiano ajusta média e variância normal a 18 dos 35
  atributos, que são binários 0/1 (in_internet, in_biblioteca, rural e outros).
  Não é aproximação, é má especificação, e aparece no pior ROC-AUC do conjunto.
- O KNN mede distância em 35 dimensões, onde a métrica euclidiana perde poder
  discriminante, e depois de padronizar trata percentual de abandono, log de
  matrícula e flag de quadra de esportes como igualmente importantes.

O MÉTODO PROPOSTO. HistGradientBoosting, gradient boosting com histogramas, o
mesmo algoritmo do LightGBM e já presente no scikit-learn, sem dependência nova.
Soma centenas de árvores rasas, então ordena em escala fina em vez de empatar;
não assume distribuição nenhuma para os atributos binários; é invariante a
escala; aprende para que lado mandar o valor ausente em cada nó, em vez de
receber a mediana; e captura interação, como escola pequena com distorção alta.

Acompanham dois modelos com função definida: a Floresta Aleatória como
verificação de robustez, e a Regressão Logística regularizada como referência
interpretável, que num projeto de política pública vale mais que meio ponto de
AUC. Os três algoritmos antigos continuam sendo treinados, apenas como
referência histórica, para que a comparação com a Etapa 10 não perca a base.

SEGUNDA MUDANÇA. A seleção de hiperparâmetros passa a ranquear por PR-AUC, com
a precisão nas 200 primeiras escolas como desempate. A Etapa 10 ranqueava por
F1 no limiar, e isso escolhia o modelo errado: a Árvore vencia em F1 (0,4375
contra 0,4317) enquanto o KNN acertava muito mais no topo da lista. Como o uso
pretendido é entregar uma lista de prioridade de visita, o que importa é o
acerto no topo, não o acerto no limiar.

A partição por estado, o alvo, a semente, a coorte mínima e o descarte por
absorção são importados da Etapa 10 em vez de copiados, para que a comparação
entre as duas etapas seja linha a linha e não possa divergir por acidente.
"""
from __future__ import annotations
import csv
import importlib.util
import json
import sys
from itertools import product
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from painel import Painel

# O nome do arquivo da Etapa 10 começa com dígito e não é importável por 'import'.
_spec=importlib.util.spec_from_file_location('etapa10',ROOT/'13_treinar_nacional.py')
etapa10=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(etapa10)
carregar=etapa10.carregar;marcar_alvo=etapa10.marcar_alvo;metricas=etapa10.metricas
bootstrap_delta=etapa10.bootstrap_delta;bootstrap_auc=etapa10.bootstrap_auc
SEED=etapa10.SEED;MIN_COORTE=etapa10.MIN_COORTE;MAX_RAZAO=etapa10.MAX_RAZAO
UF_TESTE=etapa10.UF_TESTE;UF_VALID=etapa10.UF_VALID

DADOS=ROOT/'dados';RESULT=ROOT/'resultados';GRAFICOS=ROOT/'graficos';MODELOS=ROOT/'modelos'
for p in (RESULT,GRAFICOS,MODELOS):p.mkdir(exist_ok=True)

PRINCIPAIS=['GradBoost','Floresta','Logistica']   # o método proposto e seus dois acompanhantes
REFERENCIA=['Arvore','KNN','NaiveBayes']          # os três da Etapa 10, só para comparar
ALGOS=PRINCIPAIS+REFERENCIA
TOP_K=200          # tamanho da lista de prioridade que o desempate otimiza
LIMIARES=np.round(np.arange(0.15,0.86,0.05),2)


def construir(nome,params):
    # O HistGradientBoosting parte os nós levando o ausente para um dos lados;
    # imputar pela mediana antes dele apagaria essa informação.
    if nome=='GradBoost':
        return Pipeline([('modelo',HistGradientBoostingClassifier(
            random_state=SEED,early_stopping=False,**params))])
    passos=[('imputar',SimpleImputer(strategy='median',add_indicator=True))]
    if nome not in ('Arvore','Floresta'):passos.append(('escalar',StandardScaler()))
    if nome=='Arvore':m=DecisionTreeClassifier(random_state=SEED,**params)
    elif nome=='KNN':m=KNeighborsClassifier(n_jobs=-1,**params)
    elif nome=='NaiveBayes':m=GaussianNB(**params)
    elif nome=='Floresta':m=RandomForestClassifier(random_state=SEED,n_jobs=-1,**params)
    elif nome=='Logistica':m=LogisticRegression(random_state=SEED,max_iter=2000,**params)
    else:raise ValueError(nome)
    return Pipeline(passos+[('modelo',m)])


def grade(nome):
    # As grades dos três algoritmos da Etapa 10 ficam idênticas, de propósito:
    # mudar a grade e o critério ao mesmo tempo impediria saber qual causou o quê.
    if nome=='Arvore':
        return [dict(max_depth=d,min_samples_leaf=l,criterion=c,class_weight=w)
                for d,l,c,w in product([3,5,8,12,None],[5,20,60,150],['gini','entropy'],[None,'balanced'])]
    if nome=='KNN':
        return [dict(n_neighbors=k,weights=w,p=p)
                for k,w,p in product([15,35,75,150,300],['uniform','distance'],[1,2])]
    if nome=='NaiveBayes':
        return [dict(var_smoothing=s) for s in np.logspace(-11,-1,11)]
    if nome=='Floresta':
        return [dict(n_estimators=n,max_depth=d,min_samples_leaf=l,class_weight=w)
                for n,d,l,w in product([300],[8,14,None],[5,20,60],[None,'balanced'])]
    if nome=='GradBoost':
        return [dict(learning_rate=lr,max_iter=it,max_leaf_nodes=ln,min_samples_leaf=l,
                     l2_regularization=l2,class_weight=w)
                for lr,it,ln,l,l2,w in product([0.05,0.1],[300],[15,31,63],[20,50],[0.0,1.0],
                                               [None,'balanced'])]
    if nome=='Logistica':
        return [dict(C=c,class_weight=w) for c,w in product([0.01,0.1,1.0,10.0],[None,'balanced'])]
    return []


def prec_topk(y,score,k):
    ordem=np.argsort(-score,kind='stable')
    return float(np.mean(y[ordem[:min(k,len(y))]]))


def granularidade(score,k=TOP_K):
    """Mede se o modelo consegue ordenar, que é o defeito central da Árvore.

    Um modelo que produz poucas probabilidades distintas empata escolas na
    fronteira do top-k, e aí quem decide a lista é o desempate, não o modelo.
    """
    ordem=np.argsort(-score,kind='stable')
    corte=score[ordem[min(k,len(score))-1]]
    return {'escores_distintos':int(len(np.unique(score))),
            'empates_no_corte_topk':int((score==corte).sum())}


def escolher(nome,x_tr,y_tr,x_va,y_va,p):
    """Ranqueia por PR-AUC e desempata pela precisão no topo da lista.

    Guarda também qual configuração o critério antigo (F1 no limiar) teria
    escolhido, para que a troca de critério fique documentada em números.
    """
    grid=grade(nome);melhor=None;melhor_antigo=None
    for feitos,params in enumerate(grid,1):
        modelo=construir(nome,params)
        modelo.fit(x_tr,y_tr)
        probs=modelo.predict_proba(x_va)[:,1]
        pr=average_precision_score(y_va,probs)
        auc=roc_auc_score(y_va,probs)
        p200=prec_topk(y_va,probs,TOP_K)
        posto=(round(pr,4),round(p200,4))
        if melhor is None or posto>melhor['posto']:
            melhor=dict(posto=posto,params=params,probs=probs,
                        pr_auc_validacao=round(float(pr),4),auc_validacao=round(float(auc),4),
                        p200_validacao=round(p200,4))
        f1_max=max(f1_score(y_va,(probs>=t).astype(int),zero_division=0) for t in LIMIARES)
        posto_antigo=(round(f1_max,4),round(auc,4))
        if melhor_antigo is None or posto_antigo>melhor_antigo['posto']:
            melhor_antigo=dict(posto=posto_antigo,params=params,f1=round(float(f1_max),4))
        p.barra(feitos,len(grid),f'{nome}: {len(grid)} configurações')
    p.barra(len(grid),len(grid),f'{nome}: busca concluída')

    # Com os parâmetros já fixados pelo PR-AUC, o limiar sai do F1 na validação:
    # ele só decide o corte do relatório binário, não qual modelo vence.
    f1s=[(f1_score(y_va,(melhor['probs']>=t).astype(int),zero_division=0),t) for t in LIMIARES]
    f1,limiar=max(f1s)
    melhor['limiar']=float(limiar);melhor['f1_validacao']=round(float(f1),4)
    melhor.pop('probs')
    melhor['criterio_antigo']={'params':melhor_antigo['params'],'f1_validacao':melhor_antigo['f1'],
                               'mudou':melhor_antigo['params']!=melhor['params']}
    return melhor


def main():
    p=Painel('ETAPA 11 — TROCA DO MÉTODO: GRADIENT BOOSTING E SELEÇÃO POR PR-AUC',total_etapas=5)

    p.etapa_nova('Carregando a base nacional')
    for arq in ('nacional_integrado.csv.gz','evasao_nacional.csv.gz'):
        if not (DADOS/arq).exists():
            p.erro(f'{arq} não encontrado. Rode antes: python 11_extrair_nacional.py e 12_evasao_nacional.py')
            sys.exit(1)
    ex=carregar(p)
    limiares_uf=marcar_alvo(ex,p)
    p.info('carregamento, alvo e partição importados da Etapa 10, sem alteração')
    p.fim_etapa()

    p.etapa_nova('Repartindo os estados')
    treino=[e for e in ex if e['uf'] not in UF_TESTE+UF_VALID]
    valid=[e for e in ex if e['uf'] in UF_VALID]
    teste=[e for e in ex if e['uf'] in UF_TESTE]
    p.tabela(['grupo','estados','escolas','prevalência'],
        [['treino',len({e["uf"] for e in treino}),len(treino),
          f'{100*np.mean([e["alvo"] for e in treino]):.1f}%'.replace('.',',')],
         ['validação',', '.join(UF_VALID),len(valid),
          f'{100*np.mean([e["alvo"] for e in valid]):.1f}%'.replace('.',',')],
         ['teste',', '.join(UF_TESTE),len(teste),
          f'{100*np.mean([e["alvo"] for e in teste]):.1f}%'.replace('.',',')]],
        alinhar_direita=(2,3))
    p.fim_etapa()

    atributos=[k for k in treino[0] if k not in
               ('uf','ano_base','cod_escola','escola','municipio','taxa_evasao','coorte_esperada','alvo')]
    binarios=[a for a in atributos if a.startswith('in_') or a=='rural']
    p.info(f'{len(atributos)} atributos por escola, dos quais {len(binarios)} são binários 0/1')
    mat=lambda g:(np.array([[e[k] for k in atributos] for e in g],dtype=float),
                  np.array([e['alvo'] for e in g],dtype=int))
    x_tr,y_tr=mat(treino);x_va,y_va=mat(valid);x_te,y_te=mat(teste)
    prevalencia=float(np.mean(y_te))

    p.etapa_nova(f'Busca em {sum(len(grade(a)) for a in ALGOS)} configurações (só treino e validação)')
    escolhas={}
    for algo in ALGOS:
        escolhas[algo]=escolher(algo,x_tr,y_tr,x_va,y_va,p)
        e=escolhas[algo]
        marca='proposto' if algo in PRINCIPAIS else 'referência'
        p.ok(f'{algo} ({marca}): PR-AUC val {e["pr_auc_validacao"]:.4f} | '
             f'AUC val {e["auc_validacao"]:.4f} | P@{TOP_K} val {e["p200_validacao"]:.4f} | '
             f'limiar {e["limiar"]}')
        p.info(f'   {e["params"]}')
        if e['criterio_antigo']['mudou']:
            p.aviso(f'   o critério antigo (F1) teria escolhido outra configuração: '
                    f'{e["criterio_antigo"]["params"]}')
    p.fim_etapa()

    p.etapa_nova('Re-treino em treino+validação e avaliação nos estados reservados')
    x_dev=np.vstack([x_tr,x_va]);y_dev=np.concatenate([y_tr,y_va])
    resultados=[];preds={}
    for algo in ALGOS:
        e=escolhas[algo]
        modelo=construir(algo,e['params'])
        modelo.fit(x_dev,y_dev)
        score=modelo.predict_proba(x_te)[:,1]
        pred=(score>=e['limiar']).astype(int)
        m=metricas(y_te,pred,score)
        g=granularidade(score)
        resultados.append({'algoritmo':algo,'papel':'proposto' if algo in PRINCIPAIS else 'referencia',
                           'limiar':e['limiar'],'pr_auc_validacao':e['pr_auc_validacao'],
                           'auc_validacao':e['auc_validacao'],'f1_validacao':e['f1_validacao'],
                           **m,**g})
        preds[algo]={'pred':pred,'score':score}
        joblib.dump(modelo,MODELOS/f'Etapa11_{algo}.joblib')
        p.ok(f'{algo}: PR-AUC {m["pr_auc"]:.4f} | ROC-AUC {m["roc_auc"]:.4f} | '
             f'P@50 {m["precisao_top50"]:.4f} | P@200 {m["precisao_top200"]:.4f} | '
             f'F1 {m["f1"]:.4f} | {g["escores_distintos"]} escores distintos')
    p.fim_etapa()

    p.etapa_nova('Comparando com a Etapa 10 e com as referências')
    base10={}
    arq10=RESULT/'etapa10_nacional.json'
    if arq10.exists():
        base10={r['algoritmo']:r for r in json.loads(arq10.read_text(encoding='utf-8'))['resultados']}
    else:
        p.aviso('etapa10_nacional.json não encontrado; a comparação com a Etapa 10 fica de fora')

    ordenado=sorted(resultados,key=lambda r:-r['precisao_top200'])
    p.tabela(['modelo','papel','PR-AUC','ROC-AUC','P@50','P@200','F1','P@200 Etapa 10'],
        [[r['algoritmo'],r['papel'],f'{r["pr_auc"]:.4f}'.replace('.',','),
          f'{r["roc_auc"]:.4f}'.replace('.',','),
          f'{r["precisao_top50"]:.4f}'.replace('.',','),
          f'{r["precisao_top200"]:.4f}'.replace('.',','),
          f'{r["f1"]:.4f}'.replace('.',','),
          f'{base10[r["algoritmo"]]["precisao_top200"]:.4f}'.replace('.',',')
          if r['algoritmo'] in base10 else 'novo']
         for r in ordenado],alinhar_direita=(2,3,4,5,6,7))
    p.info(f'prevalência no teste: {prevalencia:.4f}'.replace('.',',')+
           f'  —  uma lista aleatória de {TOP_K} escolas acertaria essa fração')

    # O defeito que motivou a troca, medido em cada modelo.
    p.tabela(['capacidade de ordenar','escores distintos','% das escolas',
              f'empatados no corte do top-{TOP_K}'],
        [[r['algoritmo'],r['escores_distintos'],
          f'{100*r["escores_distintos"]/len(y_te):.1f}%'.replace('.',','),
          r['empates_no_corte_topk']] for r in ordenado],alinhar_direita=(1,2,3))

    refs={'Sempre_positivo':metricas(y_te,np.ones_like(y_te)),
          'Sempre_negativo':metricas(y_te,np.zeros_like(y_te))}
    aband=np.array([e['abandono'] for e in teste],dtype=float)
    aband=np.nan_to_num(aband,nan=float(np.nanmedian(aband)))
    regra=(aband>=np.percentile(aband,75)).astype(int)
    refs['Regra_abandono']=metricas(y_te,regra,aband)

    campeao=ordenado[0]
    algo_c=campeao['algoritmo']
    comparacoes=[]
    sempre=np.ones_like(y_te)
    for r in resultados:
        algo=r['algoritmo']
        comparacoes.append({'algoritmo':algo,
            'delta_f1_vs_trivial':round(r['f1']-refs['Sempre_positivo']['f1'],4),
            'ic95_delta_f1_vs_trivial':bootstrap_delta(y_te,preds[algo]['pred'],sempre),
            'delta_f1_vs_regra':round(r['f1']-refs['Regra_abandono']['f1'],4),
            'ic95_delta_f1_vs_regra':bootstrap_delta(y_te,preds[algo]['pred'],regra),
            'ic95_roc_auc':bootstrap_auc(y_te,preds[algo]['score'])})
    p.tabela(['modelo','F1 - trivial','IC 95%','ROC-AUC','IC 95% do AUC'],
        [[c['algoritmo'],f"{c['delta_f1_vs_trivial']:+.4f}".replace('.',','),
          f"[{c['ic95_delta_f1_vs_trivial'][0]:+.4f}; {c['ic95_delta_f1_vs_trivial'][1]:+.4f}]".replace('.',','),
          f"{next(r['roc_auc'] for r in resultados if r['algoritmo']==c['algoritmo']):.4f}".replace('.',','),
          f"[{c['ic95_roc_auc'][0]:.4f}; {c['ic95_roc_auc'][1]:.4f}]".replace('.',',')]
         for c in comparacoes],alinhar_direita=(1,2,3,4))

    por_uf=[]
    for uf in UF_TESTE:
        idx=[i for i,e in enumerate(teste) if e['uf']==uf]
        if not idx:continue
        yy=y_te[idx];ss=preds[algo_c]['score'][idx];pp=preds[algo_c]['pred'][idx]
        por_uf.append({'uf':uf,'escolas':len(idx),
            'f1':round(float(f1_score(yy,pp,zero_division=0)),4),
            'roc_auc':round(float(roc_auc_score(yy,ss)),4) if len(set(yy))>1 else None,
            'precisao_top50':round(prec_topk(yy,ss,50),4)})
    p.tabela([f'por estado ({algo_c})','escolas','F1','ROC-AUC','P@50'],
        [[u['uf'],u['escolas'],f'{u["f1"]:.4f}'.replace('.',','),
          f'{u["roc_auc"]:.4f}'.replace('.',',') if u['roc_auc'] else '—',
          f'{u["precisao_top50"]:.4f}'.replace('.',',')] for u in por_uf],
        alinhar_direita=(1,2,3,4))

    # As metas do ROTEIRO.md. O veredito é automático para não depender de leitura otimista.
    metas={'precisao_top200':0.65,'precisao_top50':0.75,'roc_auc':0.70,'pr_auc':0.48}
    atingidas={k:bool(campeao[k]>=v) for k,v in metas.items()}
    p.tabela(['meta do roteiro','alvo','melhor modelo','atingida'],
        [[k,f'{v:.4f}'.replace('.',','),f'{campeao[k]:.4f}'.replace('.',','),
          'sim' if atingidas[k] else 'não'] for k,v in metas.items()],
        alinhar_direita=(1,2,3))

    melhor10=max(base10.values(),key=lambda r:r['precisao_top200']) if base10 else None
    if melhor10:
        ganho=campeao['precisao_top200']-melhor10['precisao_top200']
        p.destaque(f'P@200: {algo_c} {campeao["precisao_top200"]:.4f} contra '
                   f'{melhor10["algoritmo"]} {melhor10["precisao_top200"]:.4f} da Etapa 10 '
                   f'({ganho:+.4f})'.replace('.',','))
    significativos=[c['algoritmo'] for c in comparacoes if c['ic95_delta_f1_vs_trivial'][0]>0]
    p.destaque(('supera o chute trivial com intervalo acima de zero: '+', '.join(significativos))
               if significativos else 'nenhum modelo supera o chute trivial de forma significativa')
    if campeao['papel']=='proposto':
        p.destaque(f'o método proposto venceu: {algo_c} lidera o P@{TOP_K}')
    else:
        p.destaque(f'atenção: o melhor P@{TOP_K} ficou com {algo_c}, que é referência histórica, '
                   f'e não com o método proposto')

    # O diagnóstico que decide o resto do roteiro: atributos (Etapa 12) ou alvo (Etapa 13).
    if campeao['roc_auc']>=0.68:
        veredito=('o algoritmo era parte do gargalo; o ROC-AUC passou de 0,68 e vale investir '
                  'em atributos na Etapa 12 antes de mexer no alvo')
    elif campeao['roc_auc']<=0.66:
        veredito=('trocar de algoritmo não resolveu: o ROC-AUC ficou em ou abaixo de 0,66, o que '
                  'aponta o rótulo como gargalo e torna a Etapa 13 necessária, não opcional')
    else:
        veredito=('ganho parcial, entre 0,66 e 0,68 de ROC-AUC; as Etapas 12 e 13 seguem ambas '
                  'em aberto')
    p.destaque(f'diagnóstico: {veredito}')

    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    nomes=[r['algoritmo'] for r in ordenado]
    for ax,chave,titulo,ref,rotulo in [
            (axes[0],'pr_auc','PR-AUC nos estados reservados',prevalencia,'prevalência'),
            (axes[1],'precisao_top200',f'Precisão nas {TOP_K} primeiras',prevalencia,'prevalência'),
            (axes[2],'roc_auc','ROC-AUC nos estados reservados',0.5,'acaso')]:
        vals=[r[chave] for r in ordenado]
        cores=['#d95f0e' if r['papel']=='proposto' else '#9ecae1' for r in ordenado]
        barras=ax.bar(nomes,vals,color=cores)
        ax.axhline(ref,color='#111',linestyle='-',linewidth=1.8,label=rotulo)
        if chave in metas:
            ax.axhline(metas[chave],color='#31a354',linestyle='--',linewidth=1.5,label='meta')
        for b in barras:
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+.012,f'{b.get_height():.3f}',
                    ha='center',fontsize=8)
        ax.set_ylim(0,1);ax.set_title(titulo,fontsize=10);ax.grid(axis='y',alpha=.18)
        ax.tick_params(axis='x',labelrotation=20,labelsize=8);ax.legend(fontsize=8)
    fig.suptitle(f'Etapa 11 — laranja: métodos propostos; azul claro: referência histórica. '
                 f'Treino em {len({e["uf"] for e in treino})} estados, avaliação em '
                 f'{", ".join(UF_TESTE)} ({len(teste)} escolas)',fontsize=10)
    fig.tight_layout();fig.savefig(GRAFICOS/'etapa11_ampliado.png',dpi=180);plt.close(fig)

    relatorio={
        'descricao':'Etapa 11: troca do método de classificação e do critério de seleção',
        'metodo_proposto':'HistGradientBoostingClassifier (gradient boosting com histogramas)',
        'acompanhantes':{'Floresta':'verificação de robustez',
                         'Logistica':'referência linear interpretável'},
        'por_que_trocar':[
            'A Árvore produz 72 probabilidades distintas para 3.873 escolas; 173 das 200 do topo '
            'empatam no valor de corte, e a ordem sai do desempate, não do modelo',
            f'O Naive Bayes Gaussiano ajusta distribuição normal a {len(binarios)} atributos '
            'binários 0/1, o que é má especificação e não aproximação',
            'O KNN mede distância em 35 dimensões e, após padronizar, pesa igualmente percentual '
            'de abandono, log de matrícula e flag de infraestrutura'],
        'mudancas_sobre_etapa10':[
            'o método principal passa a ser gradient boosting; os três antigos ficam como referência',
            f'a seleção ranqueia por PR-AUC e desempata por P@{TOP_K}, no lugar de F1 no limiar',
            'o HistGradientBoosting roda sem imputação, porque trata ausentes nativamente',
            'partição, alvo, semente, coorte mínima e descarte por absorção importados da Etapa 10'],
        'alvo':'estar no quartil de maior evasão dentro do próprio estado',
        'criterio_selecao':f'PR-AUC na validação, desempate por precisão nas {TOP_K} primeiras',
        'particao':{'treino':sorted({e['uf'] for e in treino}),'validacao':UF_VALID,'teste':UF_TESTE},
        'amostra':{'treino':len(treino),'validacao':len(valid),'teste':len(teste),
                   'atributos':len(atributos),'atributos_binarios':len(binarios),
                   'coorte_minima':MIN_COORTE,'razao_maxima_observado_esperado':MAX_RAZAO,
                   'prevalencia_teste':round(prevalencia,4)},
        'atributos':atributos,'limiares_por_uf':limiares_uf,
        'configuracoes_testadas':{a:len(grade(a)) for a in ALGOS},
        'escolhas':{k:{kk:vv for kk,vv in v.items() if kk!='posto'} for k,v in escolhas.items()},
        'resultados':resultados,'referencias':refs,'por_estado_de_teste':por_uf,
        'comparacoes_com_intervalo':comparacoes,
        'melhor_modelo':algo_c,
        'metas_do_roteiro':{'alvos':metas,'valores':{k:campeao[k] for k in metas},
                            'atingidas':atingidas},
        'diagnostico':veredito,
        'cuidados':[
            'O limiar é escolhido na validação e aplicado a um modelo re-treinado em treino+validação; '
            'as escalas de probabilidade não coincidem. A calibração é tarefa da Etapa 12',
            'A avaliação usa uma única transição, 2023->2024, a única com matrícula por série nos dois anos',
            'Transferência entre escolas continua entrando como evasão no nível da escola',
            'Os estados de teste já foram examinados em etapas anteriores do projeto; isto não é '
            'validação cega independente',
            'A taxa bruta de evasão não é comparável entre redes; o alvo é relativo ao próprio estado']}
    (RESULT/'etapa11_ampliado.json').write_text(
        json.dumps(relatorio,ensure_ascii=False,indent=2,
                   default=lambda o:o.item() if isinstance(o,np.generic) else str(o)),encoding='utf-8')
    with (RESULT/'etapa11_metricas.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(resultados[0]));w.writeheader();w.writerows(resultados)
    p.fim_etapa()
    p.encerrar(f'{len(ALGOS)} algoritmos, {sum(len(grade(a)) for a in ALGOS)} configurações, '
               f'{len(teste)} escolas em {len(UF_TESTE)} estados nunca vistos')

if __name__=='__main__':main()
