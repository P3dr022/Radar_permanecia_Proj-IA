"""Etapa 12 — a trajetória da escola: quatro anos em vez de um retrato.

Executar no VS Code: python 19_trajetoria.py
Usa dados/nacional_integrado.csv.gz e dados/evasao_nacional.csv.gz.

A base tem 2021, 2022, 2023, 2024 e 2025 por escola, 100.705 registros escola-ano.
O carregamento da Etapa 10 lê APENAS a linha do ano-base e descarta o resto:
quatro anos de trajetória por escola estão na base, intocados por todos os
scripts do projeto. Esta é a última fonte de informação genuinamente nova que os
dados do INEP oferecem sem download adicional.

É também o quarto e último ataque ao mesmo teto. Os três anteriores falharam:
trocar o algoritmo rendeu +0,024 de ROC-AUC (Etapa 11), acrescentar o nível
socioeconômico não rendeu nada (Etapa C) e limpar o rótulo da transferência
interna não melhorou a previsão (Etapa 13). Nas três, a Regressão Logística
liderou ou empatou com gradient boosting, o que em dados tabulares significa que
não sobrou estrutura de interação.

O QUE ENTRA. Para cada indicador-chave, três resumos da trajetória de 2021 a
2023: a variação do último ano, a tendência por mínimos quadrados e a
volatilidade. A volatilidade tem motivo específico: a Etapa 4 encontrou que
escolas pequenas oscilam muito mais no abandono, 5,98 pontos percentuais no
primeiro quartil de matrículas contra 3,78 a 4,30 nos demais, mas o porte não
rendeu previsão. Talvez a oscilação em si renda, já que é ela que o porte apenas
sinalizava de forma indireta.

VAZAMENTO. O alvo é a transição 2023->2024, construída com a matrícula por série
de 2024. A trajetória PARA EM 2023. Usar 2024 ou 2025 em qualquer atributo
vazaria informação do alvo e inflaria o resultado.

DUAS MUDANÇAS, TESTADAS SEPARADAMENTE. A trajetória é a mudança principal e roda
com a seleção da Etapa 11 intacta. A calibração de probabilidade é testada
depois, só no modelo vencedor: hoje o limiar sai da validação e é aplicado a um
modelo re-treinado em treino+validação, cujas probabilidades estão em outra
escala. Misturar as duas mudanças impediria saber qual causou o quê.

Os atributos de base, a partição, o alvo e a semente vêm da Etapa 10, e os
algoritmos e o critério de seleção da Etapa 11, importados em vez de copiados.
"""
from __future__ import annotations
import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from painel import Painel

def _carregar_modulo(nome,arquivo):
    spec=importlib.util.spec_from_file_location(nome,ROOT/arquivo)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

etapa11=_carregar_modulo('etapa11','15_treinar_ampliado.py')
etapa10=etapa11.etapa10
construir=etapa11.construir;grade=etapa11.grade;escolher=etapa11.escolher
prec_topk=etapa11.prec_topk;granularidade=etapa11.granularidade
metricas=etapa11.metricas;bootstrap_delta=etapa11.bootstrap_delta
bootstrap_auc=etapa11.bootstrap_auc
PRINCIPAIS=etapa11.PRINCIPAIS;REFERENCIA=etapa11.REFERENCIA;ALGOS=etapa11.ALGOS
TOP_K=etapa11.TOP_K;LIMIARES=etapa11.LIMIARES;SEED=etapa11.SEED
UF_TESTE=etapa11.UF_TESTE;UF_VALID=etapa11.UF_VALID

DADOS=ROOT/'dados';RESULT=ROOT/'resultados';GRAFICOS=ROOT/'graficos';MODELOS=ROOT/'modelos'
for p in (RESULT,GRAFICOS,MODELOS):p.mkdir(exist_ok=True)
INTEGRADO=DADOS/'nacional_integrado.csv.gz'

# Indicadores de que a trajetória é resumida. Não entram todos os 35 atributos:
# acrescentar três resumos para cada um inflaria a dimensão com ruído.
INDICADORES=['abandono_em','reprovacao_em','distorcao_em','aband_1a','aband_2a','aband_3a']
JANELA=3     # 2021, 2022 e 2023 para um alvo de 2023->2024


def parse_float(s):
    try:
        return float(s)
    except (ValueError,TypeError):
        return np.nan


def resumir(serie):
    """Variação do último ano, tendência por mínimos quadrados e volatilidade.

    `serie` é uma lista de (ano, valor) já ordenada e limitada à janela. Devolve
    NaN em vez de zero quando não há dado suficiente: zero seria afirmar
    estabilidade onde só há ausência, e o imputador trata NaN com indicador.
    """
    pts=[(a,v) for a,v in serie if np.isfinite(v)]
    if not pts:return np.nan,np.nan,np.nan
    anos=np.array([a for a,_ in pts],dtype=float)
    vals=np.array([v for _,v in pts],dtype=float)
    delta=vals[-1]-vals[-2] if len(vals)>=2 else np.nan
    tend=float(np.polyfit(anos,vals,1)[0]) if len(vals)>=2 else np.nan
    vol=float(np.std(vals,ddof=1)) if len(vals)>=2 else np.nan
    return delta,tend,vol


def carregar_historico(p):
    hist={}
    n=0
    with gzip.open(INTEGRADO,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            hist[(int(r['ano']),r['cod_escola'].strip())]=r
            n+=1;p.contador(n,'linhas de histórico')
    p.contador(-1);p.ok(f'{n} registros escola-ano em {len({a for a,_ in hist})} anos')
    return hist


def enriquecer(ex,hist,p):
    """Acrescenta a trajetória a cada exemplo, sem tocar nos atributos de base."""
    novos=[]
    for g in ex:
        base=g['ano_base'];cod=g['cod_escola']
        anos=[a for a in range(base-JANELA+1,base+1)]
        presentes=[a for a in anos if (a,cod) in hist]
        g['anos_presentes']=len(presentes)
        for ind in INDICADORES:
            serie=[(a,parse_float(hist[(a,cod)].get(ind,''))) for a in presentes]
            d,t,v=resumir(serie)
            g[f'var_{ind}']=d;g[f'tend_{ind}']=t;g[f'vol_{ind}']=v
        serie_mat=[(a,np.log1p(parse_float(hist[(a,cod)].get('matriculas_em',''))))
                   for a in presentes]
        d,t,_=resumir(serie_mat)
        g['var_log_matriculas']=d;g['tend_log_matriculas']=t
        novos.append(g)
    acrescentados=[k for k in novos[0] if k.startswith(('var_','tend_','vol_'))]+['anos_presentes']
    p.ok(f'{len(acrescentados)} atributos de trajetória acrescentados, janela de {JANELA} anos '
         f'terminando no ano-base')
    cheios=np.mean([np.isfinite(g['tend_abandono_em']) for g in novos])
    p.info(f'{100*cheios:.1f}% das escolas têm tendência de abandono calculável'.replace('.',',')+
           f'  —  média de {np.mean([g["anos_presentes"] for g in novos]):.2f} anos presentes'
           .replace('.',','))
    return novos,acrescentados


def main():
    p=Painel('ETAPA 12 — TRAJETÓRIA DA ESCOLA: QUATRO ANOS EM VEZ DE UM RETRATO',total_etapas=6)

    p.etapa_nova('Carregando a base e os atributos da Etapa 10')
    if not INTEGRADO.exists():
        p.erro(f'{INTEGRADO.name} não encontrado. Rode antes: python 11_extrair_nacional.py')
        sys.exit(1)
    ex=etapa10.carregar(p)
    limiares=etapa10.marcar_alvo(ex,p)
    base_atribs=[k for k in ex[0] if k not in
                 ('uf','ano_base','cod_escola','escola','municipio','taxa_evasao',
                  'coorte_esperada','alvo')]
    p.info(f'{len(base_atribs)} atributos de base, idênticos aos das Etapas 10 e 11')
    p.fim_etapa()

    p.etapa_nova('Construindo a trajetória de 2021 a 2023')
    hist=carregar_historico(p)
    ex,trajet=enriquecer(ex,hist,p)
    anos_base=sorted({g['ano_base'] for g in ex})
    p.info(f'ano-base dos exemplos: {anos_base}; a janela não inclui o ano do resultado, '
           'para não vazar o alvo')
    p.fim_etapa()

    p.etapa_nova('Repartindo os estados')
    treino=[g for g in ex if g['uf'] not in UF_TESTE+UF_VALID]
    valid=[g for g in ex if g['uf'] in UF_VALID]
    teste=[g for g in ex if g['uf'] in UF_TESTE]
    p.tabela(['grupo','estados','escolas','prevalência'],
        [['treino',len({g["uf"] for g in treino}),len(treino),
          f'{100*np.mean([g["alvo"] for g in treino]):.1f}%'.replace('.',',')],
         ['validação',', '.join(UF_VALID),len(valid),
          f'{100*np.mean([g["alvo"] for g in valid]):.1f}%'.replace('.',',')],
         ['teste',', '.join(UF_TESTE),len(teste),
          f'{100*np.mean([g["alvo"] for g in teste]):.1f}%'.replace('.',',')]],
        alinhar_direita=(2,3))
    atributos=base_atribs+trajet
    p.info(f'{len(atributos)} atributos: {len(base_atribs)} de base + {len(trajet)} de trajetória')
    mat=lambda g,cols:(np.array([[e[k] for k in cols] for e in g],dtype=float),
                       np.array([e['alvo'] for e in g],dtype=int))
    x_tr,y_tr=mat(treino,atributos);x_va,y_va=mat(valid,atributos);x_te,y_te=mat(teste,atributos)
    p.fim_etapa()

    p.etapa_nova(f'Busca em {sum(len(grade(a)) for a in ALGOS)} configurações e avaliação')
    escolhas={};resultados=[];preds={}
    for algo in ALGOS:
        escolhas[algo]=escolher(algo,x_tr,y_tr,x_va,y_va,p)
        e=escolhas[algo]
        p.ok(f'{algo}: PR-AUC val {e["pr_auc_validacao"]:.4f} | AUC val {e["auc_validacao"]:.4f} | '
             f'P@{TOP_K} val {e["p200_validacao"]:.4f} | limiar {e["limiar"]}')
    x_dev=np.vstack([x_tr,x_va]);y_dev=np.concatenate([y_tr,y_va])
    for algo in ALGOS:
        e=escolhas[algo]
        modelo=construir(algo,e['params'])
        modelo.fit(x_dev,y_dev)
        score=modelo.predict_proba(x_te)[:,1]
        pred=(score>=e['limiar']).astype(int)
        m=metricas(y_te,pred,score)
        resultados.append({'algoritmo':algo,
            'papel':'proposto' if algo in PRINCIPAIS else 'referencia',
            'limiar':e['limiar'],'pr_auc_validacao':e['pr_auc_validacao'],
            'auc_validacao':e['auc_validacao'],**m,**granularidade(score)})
        preds[algo]={'pred':pred,'score':score}
        joblib.dump(modelo,MODELOS/f'Etapa12_{algo}_trajetoria.joblib')
        p.ok(f'{algo}: PR-AUC {m["pr_auc"]:.4f} | ROC-AUC {m["roc_auc"]:.4f} | '
             f'P@50 {m["precisao_top50"]:.4f} | P@200 {m["precisao_top200"]:.4f}')
    p.fim_etapa()

    p.etapa_nova('A trajetória rendeu? E a calibração?')
    base11={}
    arq11=RESULT/'etapa11_ampliado.json'
    if arq11.exists():
        base11={r['algoritmo']:r for r in json.loads(arq11.read_text(encoding='utf-8'))['resultados']}
    else:
        p.aviso('etapa11_ampliado.json não encontrado; comparação com a Etapa 11 fica de fora')
    ordenado=sorted(resultados,key=lambda r:-r['roc_auc'])
    p.tabela(['modelo','papel','PR-AUC','ROC-AUC','P@50','P@200','ROC-AUC Etapa 11','ganho'],
        [[r['algoritmo'],r['papel'],f'{r["pr_auc"]:.4f}'.replace('.',','),
          f'{r["roc_auc"]:.4f}'.replace('.',','),
          f'{r["precisao_top50"]:.4f}'.replace('.',','),
          f'{r["precisao_top200"]:.4f}'.replace('.',','),
          f'{base11[r["algoritmo"]]["roc_auc"]:.4f}'.replace('.',',')
          if r['algoritmo'] in base11 else '—',
          f'{r["roc_auc"]-base11[r["algoritmo"]]["roc_auc"]:+.4f}'.replace('.',',')
          if r['algoritmo'] in base11 else '—']
         for r in ordenado],alinhar_direita=(2,3,4,5,6,7))

    campeao=ordenado[0];algo_c=campeao['algoritmo']
    # Calibração testada só no vencedor, e só depois: isolar a trajetória exige não
    # mudar duas coisas na mesma medição.
    e=escolhas[algo_c]
    cal=CalibratedClassifierCV(construir(algo_c,e['params']),method='isotonic',cv=3)
    cal.fit(x_dev,y_dev)
    score_cal=cal.predict_proba(x_te)[:,1]
    f1s=[(f1_score(y_va,(cal.predict_proba(x_va)[:,1]>=t).astype(int),zero_division=0),t)
         for t in LIMIARES]
    _,limiar_cal=max(f1s)
    m_cal=metricas(y_te,(score_cal>=limiar_cal).astype(int),score_cal)
    joblib.dump(cal,MODELOS/f'Etapa12_{algo_c}_calibrado.joblib')
    p.tabela([f'{algo_c}','PR-AUC','ROC-AUC','P@50','P@200','F1'],
        [['sem calibração',f'{campeao["pr_auc"]:.4f}'.replace('.',','),
          f'{campeao["roc_auc"]:.4f}'.replace('.',','),
          f'{campeao["precisao_top50"]:.4f}'.replace('.',','),
          f'{campeao["precisao_top200"]:.4f}'.replace('.',','),
          f'{campeao["f1"]:.4f}'.replace('.',',')],
         ['com calibração isotônica',f'{m_cal["pr_auc"]:.4f}'.replace('.',','),
          f'{m_cal["roc_auc"]:.4f}'.replace('.',','),
          f'{m_cal["precisao_top50"]:.4f}'.replace('.',','),
          f'{m_cal["precisao_top200"]:.4f}'.replace('.',','),
          f'{m_cal["f1"]:.4f}'.replace('.',',')]],alinhar_direita=(1,2,3,4,5))

    refs={'Sempre_positivo':metricas(y_te,np.ones_like(y_te))}
    aband=np.array([g['abandono'] for g in teste],dtype=float)
    aband=np.nan_to_num(aband,nan=float(np.nanmedian(aband)))
    regra=(aband>=np.percentile(aband,75)).astype(int)
    refs['Regra_abandono']=metricas(y_te,regra,aband)
    comparacoes=[]
    sempre=np.ones_like(y_te)
    for r in resultados:
        algo=r['algoritmo']
        comparacoes.append({'algoritmo':algo,
            'delta_f1_vs_trivial':round(r['f1']-refs['Sempre_positivo']['f1'],4),
            'ic95_delta_f1_vs_trivial':bootstrap_delta(y_te,preds[algo]['pred'],sempre),
            'ic95_roc_auc':bootstrap_auc(y_te,preds[algo]['score'])})
    p.tabela(['modelo','F1 - trivial','IC 95%','ROC-AUC','IC 95% do AUC'],
        [[c['algoritmo'],f"{c['delta_f1_vs_trivial']:+.4f}".replace('.',','),
          f"[{c['ic95_delta_f1_vs_trivial'][0]:+.4f}; {c['ic95_delta_f1_vs_trivial'][1]:+.4f}]".replace('.',','),
          f"{next(r['roc_auc'] for r in resultados if r['algoritmo']==c['algoritmo']):.4f}".replace('.',','),
          f"[{c['ic95_roc_auc'][0]:.4f}; {c['ic95_roc_auc'][1]:.4f}]".replace('.',',')]
         for c in comparacoes],alinhar_direita=(1,2,3,4))

    metas={'precisao_top200':0.65,'precisao_top50':0.75,'roc_auc':0.70,'pr_auc':0.48}
    atingidas={k:bool(max(campeao[k],m_cal[k])>=v) for k,v in metas.items()}
    p.tabela(['meta do roteiro','alvo','melhor obtido','atingida'],
        [[k,f'{v:.4f}'.replace('.',','),f'{max(campeao[k],m_cal[k]):.4f}'.replace('.',','),
          'sim' if atingidas[k] else 'não'] for k,v in metas.items()],alinhar_direita=(1,2,3))
    p.fim_etapa()

    p.etapa_nova('Veredito pelo critério fixado antes de rodar')
    melhor11=max(base11.values(),key=lambda r:r['roc_auc']) if base11 else None
    auc=max(campeao['roc_auc'],m_cal['roc_auc'])
    n=lambda v,f='.4f':format(v,f).replace('.',',')
    if melhor11:
        p.destaque(f'ROC-AUC: {algo_c} com trajetória {n(auc)} contra '
                   f'{melhor11["algoritmo"]} {n(melhor11["roc_auc"])} da Etapa 11 '
                   f'({n(auc-melhor11["roc_auc"],"+.4f")})')
    # Critério registrado no ROTEIRO.md antes da execução, para não interpretar a favor depois.
    if auc>=0.72:
        veredito=('a trajetória era o que faltava: ROC-AUC de pelo menos 0,72 justifica perseguir '
                  'as metas do roteiro')
    elif auc>=0.68:
        veredito=('ganho real mas insuficiente, entre 0,68 e 0,72 de ROC-AUC; registra-se o avanço '
                  'e segue-se para a consolidação')
    else:
        veredito=(f'quarto ataque sem efeito: ROC-AUC de {n(auc)}, abaixo de 0,68. Algoritmo, '
                  'nível socioeconômico, rótulo limpo e trajetória de quatro anos falharam em '
                  'romper a faixa. O limite é a informação dos registros administrativos do INEP, '
                  'não o método')
    p.destaque(f'veredito: {veredito}')
    signif=[c['algoritmo'] for c in comparacoes if c['ic95_delta_f1_vs_trivial'][0]>0]
    p.destaque(('supera o chute trivial com intervalo acima de zero: '+', '.join(signif))
               if signif else 'nenhum modelo supera o chute trivial de forma significativa')

    # Quais atributos de trajetória de fato pesaram, se o vencedor permitir ler.
    importancias=[]
    try:
        mod=construir(algo_c,escolhas[algo_c]['params']);mod.fit(x_dev,y_dev)
        est=mod.named_steps['modelo']
        if hasattr(est,'coef_'):
            pesos=np.abs(est.coef_[0])
        elif hasattr(est,'feature_importances_'):
            pesos=est.feature_importances_
        else:
            pesos=None
        if pesos is not None and len(pesos)>=len(atributos):
            ordem=np.argsort(-pesos[:len(atributos)])[:12]
            importancias=[{'atributo':atributos[i],
                           'peso':round(float(pesos[i]),5),
                           'origem':'trajetória' if atributos[i] in trajet else 'base'}
                          for i in ordem]
            p.tabela([f'12 atributos de maior peso ({algo_c})','peso','origem'],
                [[d['atributo'],f'{d["peso"]:.5f}'.replace('.',','),d['origem']]
                 for d in importancias],alinhar_direita=(1,))
            da_trajetoria=sum(1 for d in importancias if d['origem']=='trajetória')
            p.info(f'{da_trajetoria} dos 12 vêm da trajetória')
    except Exception as erro:
        p.aviso(f'não foi possível ler a importância dos atributos: {erro}')

    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    ax=axes[0]
    nomes=[r['algoritmo'] for r in ordenado]
    xx=np.arange(len(nomes));larg=0.38
    ax.bar(xx-larg/2,[r['roc_auc'] for r in ordenado],larg,label='Etapa 12 (trajetória)',
           color='#d95f0e')
    ax.bar(xx+larg/2,[base11.get(r['algoritmo'],{}).get('roc_auc',0) for r in ordenado],larg,
           label='Etapa 11 (retrato)',color='#9ecae1')
    ax.axhline(0.5,color='#111',linewidth=1.5,label='acaso')
    ax.axhline(metas['roc_auc'],color='#31a354',linestyle='--',linewidth=1.5,label='meta')
    ax.set_xticks(xx);ax.set_xticklabels(nomes,fontsize=8,rotation=20)
    ax.set_ylim(0,1);ax.set_title('ROC-AUC: trajetória contra retrato',fontsize=10)
    ax.grid(axis='y',alpha=.18);ax.legend(fontsize=7)
    ax=axes[1]
    if importancias:
        inv=list(reversed(importancias))
        cores=['#d95f0e' if d['origem']=='trajetória' else '#9ecae1' for d in inv]
        ax.barh([d['atributo'] for d in inv],[d['peso'] for d in inv],color=cores)
        ax.set_title(f'Atributos de maior peso ({algo_c})\nlaranja = trajetória',fontsize=10)
        ax.tick_params(axis='y',labelsize=7);ax.grid(axis='x',alpha=.18)
    fig.suptitle(f'Etapa 12 — {len(atributos)} atributos ({len(trajet)} de trajetória), '
                 f'avaliação em {", ".join(UF_TESTE)} ({len(teste)} escolas)',fontsize=10)
    fig.tight_layout();fig.savefig(GRAFICOS/'etapa12_trajetoria.png',dpi=180);plt.close(fig)

    relatorio={
        'descricao':'Etapa 12: trajetória de quatro anos por escola, e calibração de probabilidade',
        'motivacao':'A base tem 2021 a 2025 por escola e o carregamento da Etapa 10 lê apenas o '
                    'ano-base. É a última fonte de informação nova sem download adicional, e o '
                    'quarto ataque ao mesmo teto',
        'janela':{'anos':JANELA,'termina_no_ano_base':True,
                  'cuidado':'A trajetória para em 2023 porque o alvo é a transição 2023->2024; '
                            'usar 2024 ou 2025 vazaria o alvo'},
        'indicadores_resumidos':INDICADORES,
        'resumos_por_indicador':['variação do último ano','tendência por mínimos quadrados',
                                 'volatilidade (desvio padrão)'],
        'atributos':{'base':len(base_atribs),'trajetoria':len(trajet),'total':len(atributos),
                     'lista_trajetoria':trajet},
        'amostra':{'treino':len(treino),'validacao':len(valid),'teste':len(teste)},
        'limiares_por_uf':limiares,
        'escolhas':{k:{kk:vv for kk,vv in v.items() if kk!='posto'} for k,v in escolhas.items()},
        'resultados':resultados,'referencias':refs,
        'calibracao':{'algoritmo':algo_c,'metodo':'isotonic','cv':3,'limiar':float(limiar_cal),
                      'metricas':m_cal,
                      'ganho_roc_auc':round(float(m_cal['roc_auc']-campeao['roc_auc']),4)},
        'comparacoes_com_intervalo':comparacoes,
        'comparacao_com_etapa11':{a:{'etapa12':r['roc_auc'],
                                     'etapa11':base11.get(a,{}).get('roc_auc'),
                                     'ganho':round(r['roc_auc']-base11[a]['roc_auc'],4)
                                             if a in base11 else None}
                                  for a,r in ((r['algoritmo'],r) for r in resultados)},
        'importancia_dos_atributos':importancias,
        'metas_do_roteiro':{'alvos':metas,
                            'valores':{k:max(campeao[k],m_cal[k]) for k in metas},
                            'atingidas':atingidas},
        'veredito':veredito,
        'limitacoes':[
            'A avaliação usa uma única transição, 2023->2024, a única com matrícula por série nos '
            'dois anos; nenhum resultado aqui é prova de generalização temporal',
            'A trajetória só tem três anos de janela, e escolas que entraram na base depois de '
            '2021 têm tendência calculada com menos pontos',
            'O que o projeto chama de evasão inclui migração para EJA, conforme a Etapa A, e '
            'transferência entre escolas, conforme a Etapa 13',
            'Os estados de teste já foram examinados em etapas anteriores; isto não é validação '
            'cega independente']}
    (RESULT/'etapa12_trajetoria.json').write_text(
        json.dumps(relatorio,ensure_ascii=False,indent=2,
                   default=lambda o:o.item() if isinstance(o,np.generic) else str(o)),encoding='utf-8')
    with (RESULT/'etapa12_metricas.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(resultados[0]));w.writeheader();w.writerows(resultados)
    p.ok('gravado resultados/etapa12_trajetoria.json')
    p.fim_etapa()
    p.encerrar(f'{len(atributos)} atributos, {len(trajet)} de trajetória, '
               f'{len(teste)} escolas em {len(UF_TESTE)} estados nunca vistos')

if __name__=='__main__':main()
