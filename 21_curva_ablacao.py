"""Etapa E — curvas de aprendizado e ablação de atributos: falta dado ou falta sinal?

Executar no VS Code: python 21_curva_ablacao.py
Usa dados/nacional_integrado.csv.gz e dados/evasao_nacional.csv.gz.

Esta é a etapa que fecha o projeto como experimento de aprendizado de máquina.
As anteriores mediram desempenho; esta pergunta DE ONDE VEM O TETO, e separa
empiricamente três hipóteses que até aqui estavam misturadas:

  1. FALTA VOLUME       mais escolas no treino melhorariam o modelo?
  2. FALTA DIVERSIDADE  mais estados no treino melhorariam a generalização?
  3. FALTA SINAL        os atributos disponíveis já foram esgotados?

TRÊS EXPERIMENTOS

  CURVA POR VOLUME. Treina com frações crescentes do conjunto de desenvolvimento
  (treino + validação) e avalia sempre nos mesmos sete estados reservados. Se a
  curva satura, mais dado do mesmo tipo não resolve, e o teto é informacional,
  não amostral. É a diferença entre "não conseguimos" e "provamos que não dá
  com estes atributos".

  CURVA POR DIVERSIDADE GEOGRÁFICA. Treina com k estados sorteados, de 3 a 20, e
  avalia nos mesmos sete reservados. Responde uma pergunta que a curva por
  volume não responde: o que importa é quantidade de escolas ou variedade de
  redes de ensino? O desenho do projeto é validação entre estados, então esta é
  a curva que corresponde a ele.

  ABLAÇÃO DE ATRIBUTOS. Cinco conjuntos cumulativos, dos seis algoritmos, numa
  tabela única: rendimento, mais distorção idade-série, mais porte, mais
  infraestrutura, mais trajetória. Até aqui essa comparação estava espalhada
  por seis etapas e não era lida de uma vez.

HIPERPARÂMETROS FIXOS. Nos três experimentos os hiperparâmetros são os que a
Etapa 12 escolheu, e não são re-buscados. Isso isola a variável de interesse —
volume, diversidade ou conjunto de atributos — de mudanças de configuração.
Re-buscar a cada ponto deslocaria os números um pouco e custaria horas, mas o
que está declarado aqui é o efeito do dado com o modelo mantido fixo.

Os algoritmos, a grade, o critério de seleção, a partição por UF, o alvo e a
semente vêm das Etapas 10, 11 e 12, importados em vez de copiados.
"""
from __future__ import annotations
import csv
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from painel import Painel

def _mod(nome,arquivo):
    spec=importlib.util.spec_from_file_location(nome,ROOT/arquivo)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

etapa12=_mod('etapa12','19_trajetoria.py')
etapa11=etapa12.etapa11;etapa10=etapa12.etapa10
construir=etapa11.construir;escolher=etapa11.escolher;grade=etapa11.grade
metricas=etapa11.metricas;prec_topk=etapa11.prec_topk
PRINCIPAIS=etapa11.PRINCIPAIS;ALGOS=etapa11.ALGOS;SEED=etapa11.SEED
UF_TESTE=etapa11.UF_TESTE;UF_VALID=etapa11.UF_VALID
carregar_historico=etapa12.carregar_historico;enriquecer=etapa12.enriquecer

DADOS=ROOT/'dados';RESULT=ROOT/'resultados';GRAFICOS=ROOT/'graficos'
for p in (RESULT,GRAFICOS):p.mkdir(exist_ok=True)

FRACOES=[0.05,0.10,0.20,0.35,0.50,0.75,1.00]
N_ESTADOS=[3,5,8,12,16,20]
REPETICOES=5          # sorteios por ponto, para ter dispersão e não um ponto só
ALGOS_CURVA=PRINCIPAIS   # GradBoost, Floresta, Logistica

# Conjuntos cumulativos de atributos. A classificação é por nome, e o que não cai
# em nenhum grupo entra em 'infraestrutura', que é onde moram as flags in_*.
GRUPOS=[
 ('rendimento',   ['abandono','reprovacao','aband_1a','reprov_1a','aband_2a','reprov_2a',
                   'aband_3a','reprov_3a']),
 ('+ distorcao',  ['distorcao_em','distorcao_1a','distorcao_2a','distorcao_3a']),
 ('+ porte',      ['log_matriculas','log_matriculas_bas','alunos_por_turma',
                   'alunos_por_docente','prop_integral']),
 ('+ infraestrutura',None),      # None = todas as in_* mais 'rural'
 ('+ trajetoria', None),         # None = var_*, tend_*, vol_*, anos_presentes
]


def classificar(atributos,trajet):
    """Monta os cinco conjuntos cumulativos a partir da lista real de atributos."""
    infra=[a for a in atributos if a.startswith('in_') or a=='rural']
    conj=[];acumulado=[]
    for nome,lista in GRUPOS:
        if nome=='+ infraestrutura':lista=infra
        elif nome=='+ trajetoria':lista=trajet
        presentes=[a for a in lista if a in atributos]
        acumulado=acumulado+[a for a in presentes if a not in acumulado]
        conj.append((nome,list(acumulado)))
    nao_usados=[a for a in atributos if a not in acumulado]
    return conj,nao_usados


def avaliar(algo,params,x_tr,y_tr,x_te,y_te):
    modelo=construir(algo,params)
    modelo.fit(x_tr,y_tr)
    s=modelo.predict_proba(x_te)[:,1]
    return {'roc_auc':float(metricas(y_te,(s>=0.5).astype(int),s)['roc_auc']),
            'pr_auc':float(metricas(y_te,(s>=0.5).astype(int),s)['pr_auc']),
            'p50':prec_topk(y_te,s,50),'p200':prec_topk(y_te,s,200)}


def main():
    p=Painel('ETAPA E — CURVAS DE APRENDIZADO E ABLAÇÃO: FALTA DADO OU FALTA SINAL?',
             total_etapas=6)

    p.etapa_nova('Montando a base com trajetória (igual à Etapa 12)')
    ex=etapa10.carregar(p)
    etapa10.marcar_alvo(ex,p)
    base_atribs=[k for k in ex[0] if k not in
                 ('uf','ano_base','cod_escola','escola','municipio','taxa_evasao',
                  'coorte_esperada','alvo')]
    hist=carregar_historico(p)
    ex,trajet=enriquecer(ex,hist,p)
    atributos=base_atribs+trajet
    treino=[g for g in ex if g['uf'] not in UF_TESTE+UF_VALID]
    valid=[g for g in ex if g['uf'] in UF_VALID]
    teste=[g for g in ex if g['uf'] in UF_TESTE]
    dev=treino+valid
    p.info(f'{len(atributos)} atributos; desenvolvimento com {len(dev)} escolas em '
           f'{len({g["uf"] for g in dev})} estados; teste com {len(teste)} em {len(UF_TESTE)}')
    mat=lambda g,cols:(np.array([[e[k] for k in cols] for e in g],dtype=float),
                       np.array([e['alvo'] for e in g],dtype=int))
    x_te_full,y_te=mat(teste,atributos)
    p.fim_etapa()

    p.etapa_nova('Escolhendo os hiperparâmetros uma vez, para fixá-los nos experimentos')
    x_tr,y_tr=mat(treino,atributos);x_va,y_va=mat(valid,atributos)
    escolhas={}
    for algo in ALGOS:
        escolhas[algo]=escolher(algo,x_tr,y_tr,x_va,y_va,p)
        p.ok(f'{algo}: AUC val {escolhas[algo]["auc_validacao"]:.4f}')
    p.info('estes hiperparâmetros ficam FIXOS nas curvas e na ablação, para isolar o efeito '
           'do dado')
    p.fim_etapa()

    x_dev,y_dev=mat(dev,atributos)
    rng=np.random.default_rng(SEED)

    p.etapa_nova(f'Curva por volume: {len(FRACOES)} frações × {REPETICOES} sorteios')
    curva_vol=[]
    total=len(ALGOS_CURVA)*len(FRACOES)*REPETICOES;feito=0
    for algo in ALGOS_CURVA:
        for fr in FRACOES:
            n=max(200,int(fr*len(x_dev)))
            vals=[]
            for rep in range(REPETICOES if fr<1.0 else 1):
                idx=rng.choice(len(x_dev),size=n,replace=False)
                if len(set(y_dev[idx]))<2:continue
                vals.append(avaliar(algo,escolhas[algo]['params'],
                                    x_dev[idx],y_dev[idx],x_te_full,y_te))
                feito+=1;p.barra(feito,total,f'volume: {algo}')
            if not vals:continue
            curva_vol.append({'algoritmo':algo,'fracao':fr,'escolas':n,
                'sorteios':len(vals),
                **{f'{k}_medio':round(float(np.mean([v[k] for v in vals])),4) for k in
                   ('roc_auc','pr_auc','p50','p200')},
                **{f'{k}_desvio':round(float(np.std([v[k] for v in vals])),4) for k in
                   ('roc_auc','p50')}})
    p.barra(total,total,'volume: concluído')
    campeao=max((d for d in curva_vol if d['fracao']==1.0),key=lambda d:d['roc_auc_medio'])
    alg_c=campeao['algoritmo']
    linhas=[d for d in curva_vol if d['algoritmo']==alg_c]
    p.tabela([f'curva por volume ({alg_c})','escolas','ROC-AUC','desvio','P@50'],
        [[f'{100*d["fracao"]:.0f}%'.replace('.',','),f'{d["escolas"]:,}'.replace(',','.'),
          f'{d["roc_auc_medio"]:.4f}'.replace('.',','),
          f'{d["roc_auc_desvio"]:.4f}'.replace('.',','),
          f'{d["p50_medio"]:.4f}'.replace('.',',')] for d in linhas],alinhar_direita=(1,2,3,4))
    meio=next((d for d in linhas if d['fracao']==0.50),None);cheio=linhas[-1]
    ganho_dobro=cheio['roc_auc_medio']-meio['roc_auc_medio'] if meio else np.nan
    if meio:
        # Milhar com ponto, decimal com virgula: cada um formatado a parte, porque
        # um replace na frase inteira trocaria tambem o separador do outro.
        mil=lambda v:f'{v:,}'.replace(',','.')
        dec=lambda v,f='+.4f':format(v,f).replace('.',',')
        p.destaque(f'dobrar o treino de {mil(meio["escolas"])} para {mil(cheio["escolas"])} '
                   f'escolas rendeu {dec(ganho_dobro)} de ROC-AUC')
    else:
        p.destaque('sem ponto de 50% para comparar')
    p.fim_etapa()

    p.etapa_nova(f'Curva por diversidade geográfica: {len(N_ESTADOS)} tamanhos × {REPETICOES} sorteios')
    ufs_dev=sorted({g['uf'] for g in dev})
    curva_uf=[];total=len(ALGOS_CURVA)*len(N_ESTADOS)*REPETICOES;feito=0
    for algo in ALGOS_CURVA:
        for k in N_ESTADOS:
            if k>len(ufs_dev):continue
            vals=[];tamanhos=[]
            for rep in range(REPETICOES if k<len(ufs_dev) else 1):
                sel=set(rng.choice(ufs_dev,size=k,replace=False))
                sub=[g for g in dev if g['uf'] in sel]
                if len(sub)<200:continue
                xs,ys=mat(sub,atributos)
                if len(set(ys))<2:continue
                vals.append(avaliar(algo,escolhas[algo]['params'],xs,ys,x_te_full,y_te))
                tamanhos.append(len(sub))
                feito+=1;p.barra(feito,total,f'diversidade: {algo}')
            if not vals:continue
            curva_uf.append({'algoritmo':algo,'estados':k,
                'escolas_medias':int(np.mean(tamanhos)),'sorteios':len(vals),
                **{f'{m}_medio':round(float(np.mean([v[m] for v in vals])),4) for m in
                   ('roc_auc','pr_auc','p50','p200')},
                **{f'{m}_desvio':round(float(np.std([v[m] for v in vals])),4) for m in
                   ('roc_auc','p50')}})
    p.barra(total,total,'diversidade: concluída')
    linhas=[d for d in curva_uf if d['algoritmo']==alg_c]
    p.tabela([f'curva por diversidade ({alg_c})','escolas médias','ROC-AUC','desvio','P@50'],
        [[f'{d["estados"]} estados',f'{d["escolas_medias"]:,}'.replace(',','.'),
          f'{d["roc_auc_medio"]:.4f}'.replace('.',','),
          f'{d["roc_auc_desvio"]:.4f}'.replace('.',','),
          f'{d["p50_medio"]:.4f}'.replace('.',',')] for d in linhas],alinhar_direita=(1,2,3,4))
    p.fim_etapa()

    p.etapa_nova('Ablação: cinco conjuntos de atributos × seis algoritmos')
    conjuntos,nao_usados=classificar(atributos,trajet)
    if nao_usados:
        p.aviso(f'{len(nao_usados)} atributos não caíram em nenhum grupo e ficaram fora da '
                f'ablação: {", ".join(nao_usados[:6])}')
    p.tabela(['conjunto','atributos'],
        [[nome,len(cols)] for nome,cols in conjuntos],alinhar_direita=(1,))
    ablacao=[];total=len(conjuntos)*len(ALGOS);feito=0
    for nome,cols in conjuntos:
        xd,_=mat(dev,cols);xt,_=mat(teste,cols)
        for algo in ALGOS:
            m=avaliar(algo,escolhas[algo]['params'],xd,y_dev,xt,y_te)
            ablacao.append({'conjunto':nome,'atributos':len(cols),'algoritmo':algo,
                            **{k:round(v,4) for k,v in m.items()}})
            feito+=1;p.barra(feito,total,'ablação')
    p.barra(total,total,'ablação concluída')
    p.tabela(['conjunto','nº']+ALGOS,
        [[nome,len(cols)]+[f'{next(a["roc_auc"] for a in ablacao if a["conjunto"]==nome and a["algoritmo"]==al):.4f}'.replace('.',',')
                           for al in ALGOS] for nome,cols in conjuntos],
        alinhar_direita=tuple(range(1,2+len(ALGOS))))
    p.info('valores são ROC-AUC nos sete estados reservados, hiperparâmetros fixos')
    melhor_por_conj={nome:max((a for a in ablacao if a['conjunto']==nome),
                              key=lambda a:a['roc_auc']) for nome,_ in conjuntos}
    p.tabela(['conjunto','melhor algoritmo','ROC-AUC','ganho sobre o anterior'],
        [[nome,melhor_por_conj[nome]['algoritmo'],
          f'{melhor_por_conj[nome]["roc_auc"]:.4f}'.replace('.',','),
          '—' if i==0 else
          f'{melhor_por_conj[nome]["roc_auc"]-melhor_por_conj[conjuntos[i-1][0]]["roc_auc"]:+.4f}'
          .replace('.',',')]
         for i,(nome,_) in enumerate(conjuntos)],alinhar_direita=(2,3))
    p.fim_etapa()

    p.etapa_nova('O veredito: de onde vem o teto')
    vol=[d for d in curva_vol if d['algoritmo']==alg_c]
    uf=[d for d in curva_uf if d['algoritmo']==alg_c]
    # Saturação: quanto se ganha no último dobro de dado, contra o ganho total.
    g_total=vol[-1]['roc_auc_medio']-vol[0]['roc_auc_medio']
    g_final=vol[-1]['roc_auc_medio']-vol[-3]['roc_auc_medio'] if len(vol)>=3 else np.nan
    g_uf=uf[-1]['roc_auc_medio']-uf[0]['roc_auc_medio'] if len(uf)>=2 else np.nan
    g_atrib=(melhor_por_conj[conjuntos[-1][0]]['roc_auc']
             -melhor_por_conj[conjuntos[0][0]]['roc_auc'])
    n=lambda v,f='+.4f':'—' if not np.isfinite(v) else format(v,f).replace('.',',')
    p.tabela(['fonte de ganho','medida','ganho em ROC-AUC'],
        [['volume de escolas',f'de {vol[0]["escolas"]} para {vol[-1]["escolas"]}',n(g_total)],
         ['volume, só o trecho final',f'de {vol[-3]["escolas"]} para {vol[-1]["escolas"]}',
          n(g_final)],
         ['diversidade geográfica',f'de {uf[0]["estados"]} para {uf[-1]["estados"]} estados',
          n(g_uf)],
         ['conjunto de atributos','de rendimento para tudo',n(g_atrib)]],alinhar_direita=(2,))
    satura=bool(np.isfinite(g_final) and g_final<0.01)
    if satura:
        veredito=(f'a curva satura: o último trecho de dado rendeu apenas {n(g_final)} de '
                  f'ROC-AUC, contra {n(g_atrib)} vindos dos atributos. Mais escolas do mesmo '
                  f'tipo NÃO resolvem — o teto é informacional, não amostral. O resultado '
                  f'negativo do projeto é uma propriedade dos indicadores disponíveis, não uma '
                  f'limitação de amostra')
    else:
        veredito=(f'a curva ainda sobe no trecho final ({n(g_final)}): mais dado do mesmo tipo '
                  f'ainda tem retorno, e o teto não está provado como informacional')
    p.destaque(f'veredito: {veredito}')
    if np.isfinite(g_uf) and np.isfinite(g_total) and g_uf>g_total:
        p.info('a diversidade geográfica rendeu mais que o volume: o que falta é variedade de '
               'redes de ensino, não quantidade de escolas')
    elif np.isfinite(g_uf):
        p.info('o volume rendeu mais que a diversidade geográfica')

    fig,axes=plt.subplots(1,3,figsize=(17,5))
    ax=axes[0]
    for algo in ALGOS_CURVA:
        d=[x for x in curva_vol if x['algoritmo']==algo]
        ax.errorbar([x['escolas'] for x in d],[x['roc_auc_medio'] for x in d],
                    yerr=[x['roc_auc_desvio'] for x in d],marker='o',ms=4,capsize=3,label=algo)
    ax.axhline(0.5,color='#111',lw=1.2,label='acaso')
    ax.axhline(0.70,color='#31a354',ls='--',lw=1.4,label='meta')
    ax.set_xscale('log');ax.set_xlabel('escolas no treino (escala log)')
    ax.set_ylabel('ROC-AUC no teste');ax.set_title('Curva por volume de dados',fontsize=10)
    ax.grid(alpha=.18);ax.legend(fontsize=7)
    ax=axes[1]
    for algo in ALGOS_CURVA:
        d=[x for x in curva_uf if x['algoritmo']==algo]
        ax.errorbar([x['estados'] for x in d],[x['roc_auc_medio'] for x in d],
                    yerr=[x['roc_auc_desvio'] for x in d],marker='s',ms=4,capsize=3,label=algo)
    ax.axhline(0.5,color='#111',lw=1.2);ax.axhline(0.70,color='#31a354',ls='--',lw=1.4)
    ax.set_xlabel('estados no treino');ax.set_ylabel('ROC-AUC no teste')
    ax.set_title('Curva por diversidade geográfica',fontsize=10)
    ax.grid(alpha=.18);ax.legend(fontsize=7)
    ax=axes[2]
    nomes=[nome for nome,_ in conjuntos]
    xx=np.arange(len(nomes));larg=0.13
    for i,algo in enumerate(ALGOS):
        vs=[next(a['roc_auc'] for a in ablacao if a['conjunto']==nome and a['algoritmo']==algo)
            for nome in nomes]
        ax.bar(xx+(i-len(ALGOS)/2+.5)*larg,vs,larg,label=algo)
    ax.axhline(0.5,color='#111',lw=1.2);ax.axhline(0.70,color='#31a354',ls='--',lw=1.4)
    ax.set_xticks(xx);ax.set_xticklabels([nm.replace('+ ','+\n') for nm in nomes],fontsize=7)
    ax.set_ylim(0.45,0.75);ax.set_ylabel('ROC-AUC no teste')
    ax.set_title('Ablação de atributos',fontsize=10);ax.grid(axis='y',alpha=.18)
    ax.legend(fontsize=6,ncol=2)
    fig.suptitle('Etapa E — de onde vem o teto: volume, diversidade geográfica ou atributos. '
                 f'Avaliação sempre em {", ".join(UF_TESTE)} ({len(teste)} escolas).',fontsize=10)
    fig.tight_layout();fig.savefig(GRAFICOS/'etapa_e_curva_ablacao.png',dpi=180);plt.close(fig)

    relatorio={
        'descricao':'Etapa E: curvas de aprendizado e ablação de atributos',
        'pergunta':'o teto vem de falta de volume, de falta de diversidade geográfica ou de '
                   'falta de sinal nos atributos?',
        'metodo':{'hiperparametros':'fixos, escolhidos uma vez com treino e validação, para '
                                    'isolar o efeito do dado',
                  'avaliacao':f'sempre nos mesmos {len(teste)} estados reservados',
                  'repeticoes_por_ponto':REPETICOES,
                  'fracoes':FRACOES,'tamanhos_de_estado':N_ESTADOS},
        'escolhas':{k:{kk:vv for kk,vv in v.items() if kk!='posto'} for k,v in escolhas.items()},
        'curva_por_volume':curva_vol,
        'curva_por_diversidade':curva_uf,
        'ablacao':ablacao,
        'conjuntos':[{'nome':nome,'atributos':len(cols),'lista':cols} for nome,cols in conjuntos],
        'atributos_fora_da_ablacao':nao_usados,
        'ganhos':{'volume_total':round(float(g_total),4),
                  'volume_trecho_final':None if not np.isfinite(g_final) else round(float(g_final),4),
                  'diversidade_geografica':None if not np.isfinite(g_uf) else round(float(g_uf),4),
                  'conjunto_de_atributos':round(float(g_atrib),4)},
        'satura':satura,'veredito':veredito,
        'limitacoes':[
            'Os hiperparâmetros são fixos. Re-buscá-los em cada ponto deslocaria os números, mas '
            'custaria horas e confundiria o efeito do dado com o da configuração',
            'A curva por volume sorteia escolas dentro dos mesmos 20 estados de desenvolvimento, '
            'então mede volume e não diversidade; é para isso que existe a segunda curva',
            'A avaliação usa uma única transição, 2023->2024',
            'Os estados de teste já foram examinados em etapas anteriores; isto não é validação '
            'cega independente',
            'A ablação é cumulativa, então o ganho de cada conjunto depende da ordem em que os '
            'grupos entram']}
    (RESULT/'etapa_e_curva_ablacao.json').write_text(
        json.dumps(relatorio,ensure_ascii=False,indent=2,
                   default=lambda o:(None if isinstance(o,float) and not np.isfinite(o)
                                     else o.item() if isinstance(o,np.generic) else str(o))),
        encoding='utf-8')
    with (RESULT/'etapa_e_ablacao.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ablacao[0]));w.writeheader();w.writerows(ablacao)
    with (RESULT/'etapa_e_curvas.csv').open('w',encoding='utf-8-sig',newline='') as f:
        campos=['tipo','algoritmo','eixo','escolas','roc_auc_medio','roc_auc_desvio',
                'p50_medio','pr_auc_medio','sorteios']
        w=csv.DictWriter(f,fieldnames=campos,extrasaction='ignore');w.writeheader()
        for d in curva_vol:
            w.writerow({'tipo':'volume','eixo':d['fracao'],**d})
        for d in curva_uf:
            w.writerow({'tipo':'diversidade','eixo':d['estados'],
                        'escolas':d['escolas_medias'],**d})
    p.ok('gravado resultados/etapa_e_curva_ablacao.json')
    p.fim_etapa()
    p.encerrar(f'{len(curva_vol)+len(curva_uf)} pontos de curva e {len(ablacao)} experimentos '
               f'de ablação')

if __name__=='__main__':main()
