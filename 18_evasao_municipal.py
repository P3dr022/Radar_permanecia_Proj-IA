"""Etapa 13 — evasão no nível do município: um rótulo sem transferência interna.

Executar no VS Code: python 18_evasao_municipal.py
Usa dados/nacional_integrado.csv.gz e dados/evasao_nacional.csv.gz.

POR QUE MUDAR A UNIDADE. Os cuidados registrados em resultados/etapa10_nacional.json
admitem: "transferência entre escolas continua entrando como evasão no nível da
escola". O aluno que muda de escola na mesma cidade aparece como evadido, e
nenhum algoritmo supera rótulo errado. A Etapa 11 mostrou que o teto não é do
modelo — a Regressão Logística empatou com gradient boosting, o que só acontece
quando não há mais estrutura a extrair. A Etapa C mostrou que o INSE não ajuda
no desenho atual, porque varia entre estados e o alvo é relativo à própria UF.

Somar a coorte esperada e a observada de todas as escolas do município antes de
dividir faz a transferência interna se cancelar: a escola que perdeu tem
observado abaixo do esperado e a que recebeu tem acima, e na soma os dois se
anulam. A medição deste script mostra que isso responde por 29,5% da perda
bruta no país — quase um terço.

DUAS DECISÕES QUE O CANCELAMENTO IMPÕE:

1. NÃO SE PODE FILTRAR ESCOLA ANTES DE AGREGAR. A Etapa 10 descarta escolas que
   terminam com mais de uma vez e meia a coorte esperada, porque absorveram
   outra. Descartar a escola que recebeu, mantendo a que perdeu, destrói o
   cancelamento e infla a evasão. É por isso que a taxa nacional sobe de 4,51%
   para 5,34% quando o filtro da Etapa 10 é aplicado: o filtro remove justamente
   as unidades de evasão negativa. Aqui o descarte por absorção é aplicado
   depois, no nível do município, onde o que sobra é transferência entre cidades.

2. O ALVO CONTINUA RELATIVO À UF. Quartil dentro do município é inviável: a
   mediana é de uma escola por município e só 20% têm quatro ou mais. O alvo
   passa a ser estar no quartil de maior evasão entre os MUNICÍPIOS da própria
   UF, o que mantém a prevalência em 25% e neutraliza política de rede, mas move
   a comparação para dentro do estado, entre cidades — que é onde o nível
   socioeconômico de fato varia. É a condição que faltava para o INSE ter chance.

Os algoritmos, a grade e o critério de seleção por PR-AUC são importados da
Etapa 11, e a partição por UF da Etapa 10, para que a comparação entre as etapas
seja linha a linha e não possa divergir por acidente.
"""
from __future__ import annotations
import csv
import gzip
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from painel import Painel

def _carregar_modulo(nome,arquivo):
    spec=importlib.util.spec_from_file_location(nome,ROOT/arquivo)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

# Nomes que começam com dígito não são importáveis por 'import'.
etapa11=_carregar_modulo('etapa11','15_treinar_ampliado.py')
construir=etapa11.construir;grade=etapa11.grade;escolher=etapa11.escolher
prec_topk=etapa11.prec_topk;granularidade=etapa11.granularidade
metricas=etapa11.metricas;bootstrap_delta=etapa11.bootstrap_delta
bootstrap_auc=etapa11.bootstrap_auc
PRINCIPAIS=etapa11.PRINCIPAIS;REFERENCIA=etapa11.REFERENCIA;ALGOS=etapa11.ALGOS
TOP_K=etapa11.TOP_K;SEED=etapa11.SEED
UF_TESTE=etapa11.UF_TESTE;UF_VALID=etapa11.UF_VALID

DADOS=ROOT/'dados';RESULT=ROOT/'resultados';GRAFICOS=ROOT/'graficos';MODELOS=ROOT/'modelos'
for p in (RESULT,GRAFICOS,MODELOS):p.mkdir(exist_ok=True)

INTEGRADO=DADOS/'nacional_integrado.csv.gz'
EVASAO=DADOS/'evasao_nacional.csv.gz'
INSE=DADOS/'inse_escolas_2023.csv'
MIN_COORTE_MUN=20     # coorte mínima do município
MAX_RAZAO=1.5         # aplicado no MUNICÍPIO, não na escola: aqui sobra transferência entre cidades
# Atributos de escola, idênticos aos da Etapa 10, para que a comparação seja justa.
# A agregação é média ponderada pela coorte: escola de 20 alunos não pesa igual a uma de 400.
TAXAS=['abandono_em','reprovacao_em','aband_1a','reprov_1a','aband_2a','reprov_2a',
       'aband_3a','reprov_3a','distorcao_em','distorcao_1a','distorcao_2a','distorcao_3a']


def parse_float(s):
    try:
        return float(s)
    except (ValueError,TypeError):
        return np.nan


def razao(a,b):
    return a/b if np.isfinite(a) and np.isfinite(b) and b>0 else np.nan


def media_ponderada(vals,pesos):
    v=np.array(vals,dtype=float);w=np.array(pesos,dtype=float)
    ok=np.isfinite(v)&np.isfinite(w)&(w>0)
    return float(np.sum(v[ok]*w[ok])/np.sum(w[ok])) if ok.any() and np.sum(w[ok])>0 else np.nan


def carregar(p):
    """Lê escolas SEM filtro de coorte nem de absorção, porque filtrar escola
    antes de agregar destrói o cancelamento da transferência interna."""
    atrib={};n=0
    with gzip.open(INTEGRADO,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            atrib[(int(r['ano']),r['cod_escola'].strip())]=r
            n+=1;p.contador(n,'linhas de atributos')
    p.contador(-1);p.ok(f'{n} registros de atributos')

    inse={}
    if INSE.exists():
        with INSE.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                inse[r['cod_escola'].strip()]={'media_inse':parse_float(r['media_inse']),
                                               'area':r.get('area','')}
        p.ok(f'{len(inse)} escolas com INSE 2023 (da Etapa C)')
    else:
        p.aviso('inse_escolas_2023.csv ausente; rode 17_inse_periferia.py para incluir o INSE')

    escolas=[];sem_atrib=0
    with gzip.open(EVASAO,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            esp=parse_float(r['coorte_esperada']);obs=parse_float(r['coorte_observada'])
            if not np.isfinite(esp) or esp<=0 or not np.isfinite(obs):continue
            ano=int(r['ano_base']);cod=r['cod_escola'].strip()
            a=atrib.get((ano,cod))
            if a is None:
                sem_atrib+=1;continue
            d={'uf':r['uf'],'ano_base':ano,'cod_escola':cod,
               'cod_municipio':a['cod_municipio'].strip(),'municipio':a['municipio'],
               'esperado':esp,'observado':obs,
               'matriculas_em':parse_float(a['matriculas_em']),
               'matriculas_bas':parse_float(a['matriculas_bas']),
               'matriculas_em_integral':parse_float(a['matriculas_em_integral']),
               'docentes_em':parse_float(a['docentes_em']),'turmas_em':parse_float(a['turmas_em']),
               'rural':1.0 if a['localizacao']=='Rural' else 0.0}
            for k in TAXAS:d[k]=parse_float(a[k])
            for c in [k for k in a if k.startswith('in_')]:d[c]=parse_float(a[c])
            e=inse.get(cod)
            d['media_inse']=e['media_inse'] if e else np.nan
            d['capital']=1.0 if (e and e['area']=='Capital') else (0.0 if e else np.nan)
            escolas.append(d)
    p.ok(f'{len(escolas)} escolas com coorte válida, sem filtro de tamanho nem de absorção')
    if sem_atrib:p.aviso(f'{sem_atrib} escolas sem atributos no ano-base, descartadas')
    return escolas


def medir_cancelamento(escolas,p):
    """Quantifica a transferência intramunicipal: perda somando só escolas que
    perderam, contra perda somando só municípios que perderam."""
    por_mun=defaultdict(lambda:{'esp':0.0,'obs':0.0})
    for x in escolas:
        g=por_mun[x['cod_municipio']];g['esp']+=x['esperado'];g['obs']+=x['observado']
    bruta=sum(max(0.0,x['esperado']-x['observado']) for x in escolas)
    liquida=sum(max(0.0,g['esp']-g['obs']) for g in por_mun.values())
    E=sum(x['esperado'] for x in escolas);O=sum(x['observado'] for x in escolas)
    p.tabela(['perda de alunos','total','leitura'],
        [['somando só escolas que perderam',f'{bruta:,.0f}'.replace(',','.'),
          'o que o nível da escola chama de evasão'],
         ['somando só municípios que perderam',f'{liquida:,.0f}'.replace(',','.'),
          'o que sobra depois do cancelamento'],
         ['cancelado pela agregação',f'{bruta-liquida:,.0f}'.replace(',','.'),
          f'{100*(bruta-liquida)/bruta:.1f}% era transferência interna'.replace('.',',')]],
        alinhar_direita=(1,))
    p.info(f'a taxa nacional não muda com a agregação ({100*(E-O)/E:.2f}%), porque as somas de '
           'esperado e observado são as mesmas; o que muda é o rótulo de cada unidade'
           .replace('.',','))
    return {'perda_bruta_escolas':round(bruta,0),'perda_liquida_municipios':round(liquida,0),
            'cancelado':round(bruta-liquida,0),
            'proporcao_cancelada':round(float((bruta-liquida)/bruta),4),
            'taxa_nacional':round(float((E-O)/E),4)}


def agregar(escolas,p):
    grupos=defaultdict(list)
    for x in escolas:grupos[x['cod_municipio']].append(x)
    bin_cols=sorted({k for x in escolas for k in x if k.startswith('in_')})
    municipios=[];descartados=0
    for cm,g in grupos.items():
        esp=sum(x['esperado'] for x in g);obs=sum(x['observado'] for x in g)
        if esp<MIN_COORTE_MUN:continue
        if obs>MAX_RAZAO*esp:
            descartados+=1;continue
        w=[x['esperado'] for x in g]
        mat=sum(x['matriculas_em'] for x in g if np.isfinite(x['matriculas_em']))
        tur=sum(x['turmas_em'] for x in g if np.isfinite(x['turmas_em']))
        doc=sum(x['docentes_em'] for x in g if np.isfinite(x['docentes_em']))
        integ=sum(x['matriculas_em_integral'] for x in g if np.isfinite(x['matriculas_em_integral']))
        bas=sum(x['matriculas_bas'] for x in g if np.isfinite(x['matriculas_bas']))
        inses=[x['media_inse'] for x in g if np.isfinite(x['media_inse'])]
        d={'cod_municipio':cm,'municipio':g[0]['municipio'],'uf':g[0]['uf'],
           'ano_base':g[0]['ano_base'],'escolas':len(g),
           'coorte_esperada':esp,'coorte_observada':obs,
           'taxa_evasao':float(np.clip((esp-obs)/esp,-1.0,1.0)),
           # ---- atributos
           'log_escolas':float(np.log1p(len(g))),
           'log_matriculas':float(np.log1p(mat)),'log_matriculas_bas':float(np.log1p(bas)),
           'log_coorte':float(np.log1p(esp)),
           'alunos_por_turma':razao(mat,tur),'alunos_por_docente':razao(mat,doc),
           'prop_integral':razao(integ,mat),
           'prop_rural':media_ponderada([x['rural'] for x in g],w),
           'prop_capital':media_ponderada([x['capital'] for x in g],w),
           'media_inse':media_ponderada([x['media_inse'] for x in g],w),
           # Desigualdade socioeconômica DENTRO da cidade: só existe no nível municipal.
           'desvio_inse':float(np.std(inses)) if len(inses)>1 else 0.0}
        for k in TAXAS:d[k]=media_ponderada([x[k] for x in g],w)
        for c in bin_cols:d[c]=media_ponderada([x.get(c,np.nan) for x in g],w)
        municipios.append(d)
    p.ok(f'{len(municipios)} municípios com coorte >= {MIN_COORTE_MUN}')
    p.aviso(f'{descartados} municípios descartados por terminar com mais de {MAX_RAZAO}x a coorte '
            'esperada (absorção vinda de outra cidade)')
    ns=np.array([d['escolas'] for d in municipios])
    p.info(f'escolas por município: mediana {np.median(ns):.0f}, média {ns.mean():.1f}, '
           f'máximo {ns.max()}'.replace('.',','))
    p.info(f'{100*np.mean(ns==1):.1f}% dos municípios têm uma só escola, então para eles nada muda; '
           f'os demais concentram {100*ns[ns>1].sum()/ns.sum():.1f}% das escolas'.replace('.',','))
    return municipios


def marcar_alvo(municipios,p):
    limiares={}
    for uf in sorted({d['uf'] for d in municipios}):
        g=[d for d in municipios if d['uf']==uf]
        lim=float(np.percentile([d['taxa_evasao'] for d in g],75))
        limiares[uf]=round(lim,4)
        for d in g:d['alvo']=int(d['taxa_evasao']>=lim)
    prev=float(np.mean([d['alvo'] for d in municipios]))
    p.ok(f'alvo marcado por estado, entre municípios; prevalência de {100*prev:.1f}%'
         .replace('.',','))
    return limiares,prev


def main():
    p=Painel('ETAPA 13 — EVASÃO MUNICIPAL: RÓTULO SEM TRANSFERÊNCIA INTERNA',total_etapas=6)

    p.etapa_nova('Carregando escolas sem filtro, para preservar o cancelamento')
    for arq in (INTEGRADO,EVASAO):
        if not arq.exists():
            p.erro(f'{arq.name} não encontrado. Rode antes: python 11_extrair_nacional.py e '
                   '12_evasao_nacional.py')
            sys.exit(1)
    escolas=carregar(p)
    p.fim_etapa()

    p.etapa_nova('Medindo quanto da evasão é transferência dentro da cidade')
    cancelamento=medir_cancelamento(escolas,p)
    p.destaque(f'{100*cancelamento["proporcao_cancelada"]:.1f}% da perda bruta no nível da escola '
               f'é transferência intramunicipal'.replace('.',','))
    p.fim_etapa()

    p.etapa_nova('Agregando por município')
    municipios=agregar(escolas,p)
    limiares,prevalencia=marcar_alvo(municipios,p)
    saida=DADOS/'evasao_municipal.csv'
    campos=['cod_municipio','municipio','uf','ano_base','escolas','coorte_esperada',
            'coorte_observada','taxa_evasao','media_inse','desvio_inse','prop_capital',
            'prop_rural','alvo']
    with saida.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=campos,extrasaction='ignore')
        w.writeheader()
        for d in municipios:
            w.writerow({k:(round(d[k],4) if isinstance(d.get(k),float) else d.get(k,''))
                        for k in campos})
    p.ok(f'gravado {saida.relative_to(ROOT)}')
    p.fim_etapa()

    p.etapa_nova('Repartindo os estados e montando as matrizes')
    treino=[d for d in municipios if d['uf'] not in UF_TESTE+UF_VALID]
    valid=[d for d in municipios if d['uf'] in UF_VALID]
    teste=[d for d in municipios if d['uf'] in UF_TESTE]
    p.tabela(['grupo','estados','municípios','prevalência'],
        [['treino',len({d["uf"] for d in treino}),len(treino),
          f'{100*np.mean([d["alvo"] for d in treino]):.1f}%'.replace('.',',')],
         ['validação',', '.join(UF_VALID),len(valid),
          f'{100*np.mean([d["alvo"] for d in valid]):.1f}%'.replace('.',',')],
         ['teste',', '.join(UF_TESTE),len(teste),
          f'{100*np.mean([d["alvo"] for d in teste]):.1f}%'.replace('.',',')]],
        alinhar_direita=(2,3))
    descart=('cod_municipio','municipio','uf','ano_base','taxa_evasao','coorte_esperada',
             'coorte_observada','alvo','escolas')
    atributos=[k for k in treino[0] if k not in descart]
    p.info(f'{len(atributos)} atributos por município')
    mat=lambda g:(np.array([[d[k] for k in atributos] for d in g],dtype=float),
                  np.array([d['alvo'] for d in g],dtype=int))
    x_tr,y_tr=mat(treino);x_va,y_va=mat(valid);x_te,y_te=mat(teste)

    # O INSE agora varia DENTRO do estado, entre cidades. É o teste que a Etapa C pedia.
    from scipy.stats import spearmanr
    rhos=[]
    for uf in sorted({d['uf'] for d in municipios}):
        g=[d for d in municipios if d['uf']==uf and np.isfinite(d['media_inse'])]
        if len(g)<30:continue
        r,_=spearmanr([d['media_inse'] for d in g],[d['taxa_evasao'] for d in g])
        if np.isfinite(r):rhos.append(float(r))
    rho_mun=float(np.mean(rhos)) if rhos else np.nan
    com_inse=[d for d in municipios if np.isfinite(d['media_inse'])]
    cortes=np.percentile([d['media_inse'] for d in com_inse],[25,50,75])
    quartil=lambda v:int(np.searchsorted(cortes,v,side='right'))+1
    sinal_inse=[]
    for q in (1,2,3,4):
        g=[d for d in com_inse if quartil(d['media_inse'])==q]
        if not g:continue
        sinal_inse.append({'quartil':q,'municipios':len(g),
            'prevalencia_alvo':round(float(np.mean([d['alvo'] for d in g])),4),
            'evasao_agregada':round(float((sum(d['coorte_esperada'] for d in g)
                -sum(d['coorte_observada'] for d in g))/sum(d['coorte_esperada'] for d in g)),4)})
    p.tabela(['quartil de INSE (municípios)','municípios','evasão agregada','prevalência do alvo'],
        [[f'Q{d["quartil"]}',d['municipios'],f'{100*d["evasao_agregada"]:+.2f}%'.replace('.',','),
          f'{100*d["prevalencia_alvo"]:.1f}%'.replace('.',',')] for d in sinal_inse],
        alinhar_direita=(1,2,3))
    amp_inse=max(d['prevalencia_alvo'] for d in sinal_inse)-min(d['prevalencia_alvo'] for d in sinal_inse)
    # Amplitude sozinha não distingue gradiente de ruído: quatro quartis em ordem
    # aleatória também produzem amplitude. Exigir direção consistente é o que separa
    # "o INSE informa" de "os quartis variam".
    prevs=[d['prevalencia_alvo'] for d in sorted(sinal_inse,key=lambda d:d['quartil'])]
    monotonico=(all(prevs[i]>=prevs[i+1] for i in range(len(prevs)-1))
                or all(prevs[i]<=prevs[i+1] for i in range(len(prevs)-1)))
    p.info(f'Spearman INSE x evasão dentro da UF, entre municípios: {rho_mun:+.4f}'
           .replace('.',',')+'  (na Etapa C, entre escolas, era -0,0064)')
    p.info('prevalência do alvo por quartil, em ordem: '
           +' / '.join(f'{100*v:.1f}%'.replace('.',',') for v in prevs)
           +('  (monotônica)' if monotonico else '  (NÃO monotônica)'))
    # Vírgula decimal só nos números; replace na frase inteira comeria os pontos finais.
    n=lambda v,f='.1f':format(v,f).replace('.',',')
    if amp_inse>=0.06 and monotonico and abs(rho_mun)>=0.05:
        inse_veredito=(f'o INSE ganhou sinal ao mudar a unidade: amplitude de '
                       f'{n(100*amp_inse)} pontos e direção consistente')
    elif amp_inse>=0.06:
        pico=1+int(np.argmax(prevs))
        inse_veredito=(f'a amplitude de {n(100*amp_inse)} pontos NÃO é sinal: a prevalência não '
                       f'cresce nem decresce com o INSE (o {pico}º quartil é o mais alto) e o '
                       f'Spearman dentro da UF segue em {n(rho_mun,"+.4f")}. '
                       f'É variação sem direção')
    else:
        inse_veredito=(f'o INSE continua sem sinal relevante: amplitude de apenas '
                       f'{n(100*amp_inse)} pontos')
    p.destaque(inse_veredito)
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
        joblib.dump(modelo,MODELOS/f'Etapa13_{algo}_municipal.joblib')
        p.ok(f'{algo}: PR-AUC {m["pr_auc"]:.4f} | ROC-AUC {m["roc_auc"]:.4f} | '
             f'P@50 {m["precisao_top50"]:.4f} | P@200 {m["precisao_top200"]:.4f} | F1 {m["f1"]:.4f}')
    p.fim_etapa()

    p.etapa_nova('Comparando com a Etapa 11 e com as metas')
    base11={}
    arq11=RESULT/'etapa11_ampliado.json'
    if arq11.exists():
        base11={r['algoritmo']:r for r in json.loads(arq11.read_text(encoding='utf-8'))['resultados']}
    else:
        p.aviso('etapa11_ampliado.json não encontrado; comparação com a Etapa 11 fica de fora')
    ordenado=sorted(resultados,key=lambda r:-r['precisao_top200'])
    p.tabela(['modelo','papel','PR-AUC','ROC-AUC','P@50','P@200','ROC-AUC Etapa 11'],
        [[r['algoritmo'],r['papel'],f'{r["pr_auc"]:.4f}'.replace('.',','),
          f'{r["roc_auc"]:.4f}'.replace('.',','),
          f'{r["precisao_top50"]:.4f}'.replace('.',','),
          f'{r["precisao_top200"]:.4f}'.replace('.',','),
          f'{base11[r["algoritmo"]]["roc_auc"]:.4f}'.replace('.',',')
          if r['algoritmo'] in base11 else '—']
         for r in ordenado],alinhar_direita=(2,3,4,5,6))
    prev_te=float(np.mean(y_te))
    p.info(f'prevalência no teste: {prev_te:.4f}'.replace('.',',')+
           f'  —  {len(teste)} municípios, contra 3.873 escolas na Etapa 11')

    refs={'Sempre_positivo':metricas(y_te,np.ones_like(y_te))}
    aband=np.array([d['abandono_em'] for d in teste],dtype=float)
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

    campeao=ordenado[0]
    metas={'precisao_top200':0.65,'precisao_top50':0.75,'roc_auc':0.70,'pr_auc':0.48}
    atingidas={k:bool(campeao[k]>=v) for k,v in metas.items()}
    p.tabela(['meta do roteiro','alvo','melhor modelo','atingida'],
        [[k,f'{v:.4f}'.replace('.',','),f'{campeao[k]:.4f}'.replace('.',','),
          'sim' if atingidas[k] else 'não'] for k,v in metas.items()],alinhar_direita=(1,2,3))

    melhor11=max(base11.values(),key=lambda r:r['roc_auc']) if base11 else None
    if melhor11:
        d_auc=campeao['roc_auc']-melhor11['roc_auc']
        p.destaque(f'ROC-AUC: {campeao["algoritmo"]} {campeao["roc_auc"]:.4f} no município contra '
                   f'{melhor11["algoritmo"]} {melhor11["roc_auc"]:.4f} na escola '
                   f'({d_auc:+.4f})'.replace('.',','))
        if d_auc>0.02:
            veredito=('limpar o rótulo funcionou: a mudança de unidade rendeu mais que todas as '
                      'trocas de algoritmo somadas, o que confirma que o teto era do rótulo')
        elif d_auc>0:
            veredito=('a mudança de unidade rendeu pouco; o rótulo era parte do problema, mas não '
                      'o principal')
        else:
            veredito=('limpar o rótulo não melhorou a previsão. Com a transferência interna '
                      'removida e menos unidades, o sinal não aumenta: o limite é da informação '
                      'disponível, não do rótulo nem do algoritmo')
    else:
        veredito='sem a Etapa 11 para comparar'
    signif=[c['algoritmo'] for c in comparacoes if c['ic95_delta_f1_vs_trivial'][0]>0]
    p.destaque(('supera o chute trivial com intervalo acima de zero: '+', '.join(signif))
               if signif else 'nenhum modelo supera o chute trivial de forma significativa')
    p.destaque(f'diagnóstico: {veredito}')

    por_uf=[]
    algo_c=campeao['algoritmo']
    for uf in UF_TESTE:
        idx=[i for i,d in enumerate(teste) if d['uf']==uf]
        if not idx:continue
        yy=y_te[idx];ss=preds[algo_c]['score'][idx];pp=preds[algo_c]['pred'][idx]
        por_uf.append({'uf':uf,'municipios':len(idx),
            'f1':round(float(f1_score(yy,pp,zero_division=0)),4),
            'roc_auc':round(float(roc_auc_score(yy,ss)),4) if len(set(yy))>1 else None,
            'precisao_top20':round(prec_topk(yy,ss,20),4)})
    p.tabela([f'por estado ({algo_c})','municípios','F1','ROC-AUC','P@20'],
        [[u['uf'],u['municipios'],f'{u["f1"]:.4f}'.replace('.',','),
          f'{u["roc_auc"]:.4f}'.replace('.',',') if u['roc_auc'] else '—',
          f'{u["precisao_top20"]:.4f}'.replace('.',',')] for u in por_uf],
        alinhar_direita=(1,2,3,4))

    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    ax=axes[0]
    nomes=[r['algoritmo'] for r in ordenado]
    cores=['#d95f0e' if r['papel']=='proposto' else '#9ecae1' for r in ordenado]
    ax.bar(nomes,[r['roc_auc'] for r in ordenado],color=cores)
    ax.axhline(0.5,color='#111',linewidth=1.8,label='acaso')
    ax.axhline(metas['roc_auc'],color='#31a354',linestyle='--',linewidth=1.5,label='meta')
    if melhor11:
        ax.axhline(melhor11['roc_auc'],color='#756bb1',linestyle=':',linewidth=2,
                   label=f'melhor da Etapa 11')
    ax.set_ylim(0,1);ax.set_title('ROC-AUC nos estados reservados',fontsize=10)
    ax.tick_params(axis='x',labelrotation=20,labelsize=8);ax.grid(axis='y',alpha=.18)
    ax.legend(fontsize=7)
    ax=axes[1]
    ax.bar([f'Q{d["quartil"]}' for d in sinal_inse],
           [100*d['prevalencia_alvo'] for d in sinal_inse],color='#2c7fb8')
    ax.axhline(100*prevalencia,color='#111',linewidth=1.8,label='prevalência')
    ax.set_title('Prevalência do alvo por quartil de INSE\n(unidade = município)',fontsize=10)
    ax.set_ylabel('%');ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8)
    ax=axes[2]
    ax.bar(['perda bruta\n(escolas)','perda líquida\n(municípios)'],
           [cancelamento['perda_bruta_escolas'],cancelamento['perda_liquida_municipios']],
           color=['#cb181d','#31a354'])
    ax.set_title(f'Transferência intramunicipal:\n'
                 f'{100*cancelamento["proporcao_cancelada"]:.1f}% da perda se cancela',fontsize=10)
    ax.set_ylabel('alunos');ax.grid(axis='y',alpha=.18)
    fig.suptitle(f'Etapa 13 — unidade de análise = município. {len(municipios)} municípios, '
                 f'treino em {len({d["uf"] for d in treino})} estados, '
                 f'avaliação em {", ".join(UF_TESTE)}',fontsize=10)
    fig.tight_layout();fig.savefig(GRAFICOS/'etapa13_municipal.png',dpi=180);plt.close(fig)

    relatorio={
        'descricao':'Etapa 13: evasão agregada por município, rótulo sem transferência interna',
        'motivacao':'A Etapa 11 mostrou que o teto não é do algoritmo (a Logística empatou com '
                    'gradient boosting) e a Etapa C mostrou que o INSE não ajuda quando o alvo é '
                    'relativo à UF entre escolas. Agregar por município remove a transferência '
                    'interna do rótulo e move a comparação para dentro do estado, entre cidades',
        'decisoes':[
            'Escolas NÃO são filtradas por coorte nem por absorção antes de agregar, porque '
            'descartar a escola que recebeu e manter a que perdeu destrói o cancelamento. O '
            'filtro da Etapa 10 faz a taxa nacional subir de 4,51% para 5,34% por esse motivo',
            f'O descarte por absorção (acima de {MAX_RAZAO}x) é aplicado no município, onde o que '
            'sobra é transferência entre cidades',
            'O alvo continua relativo à UF, agora entre municípios: quartil dentro do município é '
            'inviável porque a mediana é de uma escola por município',
            'Algoritmos, grade e critério de seleção por PR-AUC importados da Etapa 11; partição '
            'por UF importada da Etapa 10'],
        'cancelamento_intramunicipal':cancelamento,
        'amostra':{'escolas_de_entrada':len(escolas),'municipios':len(municipios),
                   'treino':len(treino),'validacao':len(valid),'teste':len(teste),
                   'atributos':len(atributos),'coorte_minima_municipio':MIN_COORTE_MUN,
                   'razao_maxima':MAX_RAZAO,'prevalencia':round(prevalencia,4),
                   'prevalencia_teste':round(prev_te,4)},
        'atributos':atributos,'limiares_por_uf':limiares,
        'inse_na_nova_unidade':{'spearman_dentro_da_uf_entre_municipios':
                                    None if not np.isfinite(rho_mun) else round(rho_mun,4),
                                'spearman_entre_escolas_na_etapa_c':-0.0064,
                                'por_quartil':sinal_inse,'amplitude':round(float(amp_inse),4),
                                'monotonico':bool(monotonico),'veredito':inse_veredito},
        'escolhas':{k:{kk:vv for kk,vv in v.items() if kk!='posto'} for k,v in escolhas.items()},
        'resultados':resultados,'referencias':refs,'por_estado_de_teste':por_uf,
        'comparacoes_com_intervalo':comparacoes,
        'melhor_modelo':algo_c,
        'metas_do_roteiro':{'alvos':metas,'valores':{k:campeao[k] for k in metas},
                            'atingidas':atingidas},
        'diagnostico':veredito,
        'limitacoes':[
            'A pergunta mudou: deixou de ser "qual escola visitar" e passou a ser "qual rede '
            'municipal priorizar". Isso é decisão de pesquisa, não consequência técnica',
            f'As unidades caíram de 18.472 escolas para {len(municipios)} municípios, então os '
            'intervalos de confiança alargam',
            'Transferência ENTRE municípios continua entrando como evasão',
            'A avaliação usa uma única transição, 2023->2024',
            'O que o projeto chama de evasão inclui migração para EJA, conforme a Etapa A',
            'Os estados de teste já foram examinados em etapas anteriores; isto não é validação '
            'cega independente']}
    (RESULT/'etapa13_municipal.json').write_text(
        json.dumps(relatorio,ensure_ascii=False,indent=2,
                   default=lambda o:o.item() if isinstance(o,np.generic) else str(o)),encoding='utf-8')
    with (RESULT/'etapa13_metricas.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(resultados[0]));w.writeheader();w.writerows(resultados)
    p.ok('gravado resultados/etapa13_municipal.json')
    p.fim_etapa()
    p.encerrar(f'{len(municipios)} municípios, {len(teste)} avaliados em {len(UF_TESTE)} estados '
               f'nunca vistos')

if __name__=='__main__':main()
