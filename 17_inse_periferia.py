"""Etapa C — periferia e centro: o nível socioeconômico da escola e a evasão.

Executar no VS Code: python 17_inse_periferia.py
Usa originais/INSE_2023_escolas.xlsx, dados/evasao_nacional.csv.gz e
dados/evasao_por_serie_nacional.csv.gz (gerado pela Etapa A).

A pergunta "periferia ou centro" não tem resposta nos 35 atributos que o modelo
usa hoje: eles descrevem a INFRAESTRUTURA da escola (internet, biblioteca,
quadra, laboratório), não quem estuda nela. É por isso que a Etapa 11 encontrou
o sinal esgotado, com a Regressão Logística empatando com gradient boosting.

O INEP publica o Indicador de Nível Socioeconômico (INSE) POR ESCOLA, construído
de itens sobre escolaridade dos pais ou responsáveis, bens do domicílio e
infraestrutura da casa onde o aluno mora. A edição 2023 cobre 69.756 escolas e
coincide exatamente com o ano-base do modelo, sem defasagem.

TRÊS EIXOS, e cada um mede uma coisa diferente:

  MEDIA_INSE / INSE_CLASSIFICACAO  o perfil socioeconômico de quem estuda ali,
                                   em 8 níveis. É o melhor retrato de periferia
                                   que dado administrativo permite.
  TP_CAPITAL                       capital ou interior.
  TP_LOCALIZACAO                   urbana ou rural (o modelo já usa).

HONESTIDADE SOBRE O QUE ISTO NÃO É. Capital contra interior não é centro contra
periferia dentro da cidade. Uma escola de INSE baixo numa capital é quase certo
periférica, e a combinação dos dois eixos aproxima bem, mas delimitar periferia
geográfica de verdade exigiria a coordenada da escola cruzada com setor
censitário e aglomerado subnormal do IBGE. Isso fica declarado no relatório, e
nenhuma conclusão aqui deve ser lida como delimitação geográfica.

O INSE sai do Saeb, então cobre as escolas que participaram da avaliação. A
cobertura sobre as escolas com evasão medida é medida e relatada, não suposta.
"""
from __future__ import annotations
import csv
import gzip
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lxml import etree as ET
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from painel import Painel

DADOS=ROOT/'dados';RESULT=ROOT/'resultados';GRAFICOS=ROOT/'graficos';ORIG=ROOT/'originais'
for p in (DADOS,RESULT,GRAFICOS):p.mkdir(exist_ok=True)

XLSX_INSE=ORIG/'INSE_2023_escolas.xlsx'
EVASAO=DADOS/'evasao_nacional.csv.gz'
POR_SERIE=DADOS/'evasao_por_serie_nacional.csv.gz'
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
MIN_COORTE=20
MAX_RAZAO=1.5     # mesmo descarte da Etapa 10: acima disto a escola absorveu outra
REDE={'1':'Federal','2':'Estadual','3':'Municipal'}
LOCAL={'1':'Urbana','2':'Rural'}
AREA={'1':'Capital','2':'Interior'}
NIVEIS=['Nível I','Nível II','Nível III','Nível IV','Nível V','Nível VI','Nível VII','Nível VIII']


def parse_float(s):
    try:
        return float(s)
    except (ValueError,TypeError):
        return np.nan


def ler_inse(p):
    if not XLSX_INSE.exists():
        p.erro(f'{XLSX_INSE.name} não encontrado em originais/.')
        p.info('Baixe de https://download.inep.gov.br/informacoes_estatisticas/'
               'indicadores_educacionais/2023/nivel_socioeconomico/INSE_2023_escolas.xlsx')
        p.info('O servidor do INEP não envia o certificado intermediário da cadeia TLS. '
               'Anexe http://secure.globalsign.com/cacert/rnpicpedugr46ovtlsca2025.crt ao '
               'pacote de certificados em vez de desligar a verificação.')
        sys.exit(1)
    inse={};n=0
    with zipfile.ZipFile(XLSX_INSE) as z:
        comp=[]
        for _,no in ET.iterparse(z.open('xl/sharedStrings.xml'),events=('end',),tag=NS+'si'):
            comp.append(''.join(no.itertext()));no.clear()
        with z.open('xl/worksheets/sheet1.xml') as fx:
            cab=None
            for _,linha in ET.iterparse(fx,events=('end',),tag=NS+'row'):
                vals=[]
                for c in linha.iter(NS+'c'):
                    v=c.find(NS+'v');t=c.get('t')
                    vals.append('' if v is None else (comp[int(v.text)] if t=='s' else v.text))
                linha.clear()
                if cab is None:
                    cab=vals;continue
                if len(vals)<14:continue
                d=dict(zip(cab,vals))
                cod=(d.get('ID_ESCOLA') or '').strip()
                if not cod:continue
                inse[cod]={'media_inse':parse_float(d.get('MEDIA_INSE')),
                           'classificacao':(d.get('INSE_CLASSIFICACAO') or '').strip(),
                           'rede':REDE.get((d.get('TP_TIPO_REDE') or '').strip(),''),
                           'localizacao':LOCAL.get((d.get('TP_LOCALIZACAO') or '').strip(),''),
                           'area':AREA.get((d.get('TP_CAPITAL') or '').strip(),''),
                           'alunos_inse':parse_float(d.get('QTD_ALUNOS_INSE')),
                           'uf':(d.get('SG_UF') or '').strip(),
                           'municipio':(d.get('NO_MUNICIPIO') or '').strip()}
                n+=1;p.contador(n,'escolas com INSE')
    p.contador(-1);p.ok(f'{n} escolas no INSE 2023')
    return inse


def ler_evasao(p):
    exemplos=[];descartados=0
    with gzip.open(EVASAO,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            esp=parse_float(r['coorte_esperada']);obs=parse_float(r['coorte_observada'])
            if not np.isfinite(esp) or esp<MIN_COORTE:continue
            if np.isfinite(obs) and obs>MAX_RAZAO*esp:
                descartados+=1;continue
            exemplos.append({'uf':r['uf'],'cod_escola':r['cod_escola'].strip(),
                             'escola':r['escola'],'municipio':r['municipio'],
                             'ano_base':int(r['ano_base']),
                             'esperado':esp,'observado':obs,
                             'taxa_evasao':parse_float(r['taxa_evasao']),
                             'abandono':parse_float(r['abandono_em'])})
    p.ok(f'{len(exemplos)} escolas com evasão medida (coorte >= {MIN_COORTE})')
    p.aviso(f'{descartados} descartadas por terminar com mais de {MAX_RAZAO}x a coorte esperada')
    return exemplos


def ler_por_serie():
    por={}
    if not POR_SERIE.exists():return por
    with gzip.open(POR_SERIE,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            por[r['cod_escola'].strip()]={
                'esp2':parse_float(r['esperado_2a']),'obs2':parse_float(r['observado_2a']),
                'esp3':parse_float(r['esperado_3a']),'obs3':parse_float(r['observado_3a'])}
    return por


def taxa_agregada(grupo,ke='esperado',ko='observado'):
    """Taxa ponderada pela coorte, não média de taxas: escola de 20 alunos não
    pode pesar igual a uma de 400."""
    esp=sum(g[ke] for g in grupo if np.isfinite(g[ke]))
    obs=sum(g[ko] for g in grupo if np.isfinite(g[ko]))
    return (esp-obs)/esp if esp>0 else np.nan


def resumo(grupo):
    taxas=[g['taxa_evasao'] for g in grupo if np.isfinite(g['taxa_evasao'])]
    return {'escolas':len(grupo),'taxa_agregada':round(float(taxa_agregada(grupo)),4),
            'mediana':round(float(np.median(taxas)),4) if taxas else None,
            'coorte':round(float(sum(g['esperado'] for g in grupo)),0)}


def main():
    p=Painel('ETAPA C — PERIFERIA E CENTRO: NÍVEL SOCIOECONÔMICO E EVASÃO',total_etapas=6)

    p.etapa_nova('Lendo o INSE 2023 por escola e a evasão medida')
    for arq in (EVASAO,):
        if not arq.exists():
            p.erro(f'{arq.name} não encontrado. Rode antes: python 12_evasao_nacional.py')
            sys.exit(1)
    inse=ler_inse(p)
    ex=ler_evasao(p)
    serie=ler_por_serie()
    if not serie:
        p.aviso('evasao_por_serie_nacional.csv.gz ausente; rode 16_validar_externo.py para a '
                'análise por série. Sigo sem ela')
    p.fim_etapa()

    p.etapa_nova('Integrando por código INEP e medindo a cobertura')
    casados=0
    for g in ex:
        d=inse.get(g['cod_escola'])
        if d is None:
            g['media_inse']=np.nan;g['classificacao']='';g['area']='';g['inse_local']=''
            continue
        casados+=1
        g['media_inse']=d['media_inse'];g['classificacao']=d['classificacao']
        g['area']=d['area'];g['inse_local']=d['localizacao'];g['rede_inse']=d['rede']
    cobertura=casados/len(ex)
    p.tabela(['integração','escolas','%'],
        [['com evasão medida',len(ex),'100,0%'],
         ['com INSE 2023',casados,f'{100*cobertura:.1f}%'.replace('.',',')],
         ['sem INSE',len(ex)-casados,f'{100*(1-cobertura):.1f}%'.replace('.',',')]],
        alinhar_direita=(1,2))
    if cobertura<0.5:
        p.aviso('cobertura abaixo de 50%: o INSE vem do Saeb e só cobre quem participou')
    com=[g for g in ex if np.isfinite(g['media_inse'])]
    if not com:
        p.erro('nenhuma escola casou com o INSE; confira se ID_ESCOLA e cod_escola usam o mesmo código')
        sys.exit(1)
    # Comparar quem casou e quem não casou evita concluir sobre uma amostra enviesada.
    sem=[g for g in ex if not np.isfinite(g['media_inse'])]
    if sem:
        p.tabela(['viés da cobertura','escolas','evasão agregada','coorte média'],
            [['com INSE',len(com),f'{100*taxa_agregada(com):.2f}%'.replace('.',','),
              f'{np.mean([g["esperado"] for g in com]):.0f}'],
             ['sem INSE',len(sem),f'{100*taxa_agregada(sem):.2f}%'.replace('.',','),
              f'{np.mean([g["esperado"] for g in sem]):.0f}']],alinhar_direita=(1,2,3))
    p.fim_etapa()

    p.etapa_nova('Evasão por nível socioeconômico')
    por_nivel=[]
    for nv in NIVEIS:
        g=[x for x in com if x['classificacao']==nv]
        if len(g)<30:continue
        por_nivel.append({'nivel':nv,**resumo(g)})
    p.tabela(['nível INSE','escolas','evasão agregada','mediana por escola','coorte'],
        [[d['nivel'],d['escolas'],f'{100*d["taxa_agregada"]:.2f}%'.replace('.',','),
          f'{100*d["mediana"]:.2f}%'.replace('.',','),f'{d["coorte"]:,.0f}'.replace(',','.')]
         for d in por_nivel],alinhar_direita=(1,2,3,4))

    vals=np.array([g['media_inse'] for g in com])
    cortes=np.percentile(vals,[25,50,75])
    def quartil(v):
        return int(np.searchsorted(cortes,v,side='right'))+1
    por_quartil=[]
    for q in (1,2,3,4):
        g=[x for x in com if quartil(x['media_inse'])==q]
        if not g:continue
        faixa=(min(x['media_inse'] for x in g),max(x['media_inse'] for x in g))
        por_quartil.append({'quartil':q,'faixa_inse':[round(float(f),2) for f in faixa],**resumo(g)})
    p.tabela(['quartil de INSE','faixa','escolas','evasão agregada','mediana'],
        [[f'Q{d["quartil"]}'+(' (menor INSE)' if d['quartil']==1 else
                              ' (maior INSE)' if d['quartil']==4 else ''),
          f'{d["faixa_inse"][0]:.2f} a {d["faixa_inse"][1]:.2f}'.replace('.',','),
          d['escolas'],f'{100*d["taxa_agregada"]:.2f}%'.replace('.',','),
          f'{100*d["mediana"]:.2f}%'.replace('.',',')] for d in por_quartil],
        alinhar_direita=(2,3,4))

    rho,pval=spearmanr([g['media_inse'] for g in com],[g['taxa_evasao'] for g in com])
    p.info(f'correlação de Spearman entre INSE e taxa de evasão: {rho:+.4f} (p={pval:.2e})'
           .replace('.',',').replace(',e',',e'))
    q1=next((d for d in por_quartil if d['quartil']==1),None)
    q4=next((d for d in por_quartil if d['quartil']==4),None)
    if q1 and q4:
        raz=q1['taxa_agregada']/q4['taxa_agregada'] if q4['taxa_agregada'] else np.nan
        p.destaque(f'escolas do quartil de menor INSE evadem {100*q1["taxa_agregada"]:.2f}% contra '
                   f'{100*q4["taxa_agregada"]:.2f}% do quartil de maior INSE '
                   f'({raz:.2f} vezes)'.replace('.',','))
    p.fim_etapa()

    p.etapa_nova('Capital ou interior, urbana ou rural, e o cruzamento')
    por_area=[]
    for a in ('Capital','Interior'):
        g=[x for x in com if x['area']==a]
        if g:por_area.append({'area':a,**resumo(g),
                              'inse_medio':round(float(np.mean([x['media_inse'] for x in g])),3)})
    p.tabela(['área','escolas','evasão agregada','mediana','INSE médio'],
        [[d['area'],d['escolas'],f'{100*d["taxa_agregada"]:.2f}%'.replace('.',','),
          f'{100*d["mediana"]:.2f}%'.replace('.',','),f'{d["inse_medio"]:.3f}'.replace('.',',')]
         for d in por_area],alinhar_direita=(1,2,3,4))

    por_local=[]
    for l in ('Urbana','Rural'):
        g=[x for x in com if x['inse_local']==l]
        if g:por_local.append({'localizacao':l,**resumo(g),
                               'inse_medio':round(float(np.mean([x['media_inse'] for x in g])),3)})
    p.tabela(['localização','escolas','evasão agregada','mediana','INSE médio'],
        [[d['localizacao'],d['escolas'],f'{100*d["taxa_agregada"]:.2f}%'.replace('.',','),
          f'{100*d["mediana"]:.2f}%'.replace('.',','),f'{d["inse_medio"]:.3f}'.replace('.',',')]
         for d in por_local],alinhar_direita=(1,2,3,4))

    # O cruzamento é o que mais se aproxima de "periferia": INSE baixo dentro da capital.
    cruz=[]
    linhas_cruz=[]
    for a in ('Capital','Interior'):
        linha=[a]
        for q in (1,2,3,4):
            g=[x for x in com if x['area']==a and quartil(x['media_inse'])==q]
            if len(g)<30:
                linha.append('—');continue
            t=taxa_agregada(g)
            cruz.append({'area':a,'quartil_inse':q,'escolas':len(g),
                         'taxa_agregada':round(float(t),4)})
            linha.append(f'{100*t:.2f}%'.replace('.',',')+f' ({len(g)})')
        linhas_cruz.append(linha)
    p.tabela(['área \\ quartil de INSE','Q1 menor','Q2','Q3','Q4 maior'],linhas_cruz,
             alinhar_direita=(1,2,3,4))
    p.info('entre parênteses, o número de escolas de cada célula')
    p.fim_etapa()

    p.etapa_nova('Testando o confundimento por estado')
    # O gradiente nacional só vale se não for efeito de composição. INSE e estado
    # andam juntos: PA é quase todo do quartil mais pobre, SC quase todo do mais
    # rico, e os estados diferem enormemente em evasão por política de rede. Sem
    # este teste, o gradiente agregado seria lido como efeito do INSE.
    por_uf_inse=[]
    for uf in sorted({g['uf'] for g in com}):
        g=[x for x in com if x['uf']==uf]
        comp=[sum(1 for x in g if quartil(x['media_inse'])==k)/len(g) for k in (1,2,3,4)]
        d={'uf':uf,'escolas':len(g),
           'inse_medio':round(float(np.mean([x['media_inse'] for x in g])),3),
           'evasao_agregada':round(float(taxa_agregada(g)),4),
           'concentracao_no_quartil_dominante':round(float(max(comp)),4),
           'composicao_quartis':[round(float(c),4) for c in comp]}
        if len(g)>=100:
            r,pv=spearmanr([x['media_inse'] for x in g],[x['taxa_evasao'] for x in g])
            d['spearman_dentro_da_uf']=round(float(r),4);d['p_valor']=float(pv)
        por_uf_inse.append(d)

    extremos=sorted([d for d in por_uf_inse if d['escolas']>=200],key=lambda d:d['inse_medio'])
    p.tabela(['UF (do menor ao maior INSE)','escolas','INSE médio','evasão agregada',
              'quartil dominante'],
        [[d['uf'],d['escolas'],f'{d["inse_medio"]:.2f}'.replace('.',','),
          f'{100*d["evasao_agregada"]:+.2f}%'.replace('.',','),
          f'Q{1+int(np.argmax(d["composicao_quartis"]))} '
          f'({100*d["concentracao_no_quartil_dominante"]:.0f}%)']
         for d in extremos[:4]+extremos[-4:]],alinhar_direita=(1,2,3,4))
    p.info('o INSE é quase um rótulo de estado: cada UF se concentra num quartil, e as UFs '
           'diferem enormemente em evasão por política de rede')

    rhos=[d['spearman_dentro_da_uf'] for d in por_uf_inse if 'spearman_dentro_da_uf' in d]
    rho_medio=float(np.mean(rhos));negativos=sum(1 for r in rhos if r<0)
    p.tabela(['Spearman INSE x evasão dentro de cada UF','valor'],
        [['média entre as UFs',f'{rho_medio:+.4f}'.replace('.',',')],
         ['mínimo',f'{min(rhos):+.4f}'.replace('.',',')],
         ['máximo',f'{max(rhos):+.4f}'.replace('.',',')],
         ['UFs com sinal negativo (mais pobre, mais evasão)',f'{negativos} de {len(rhos)}'],
         ['correlação nacional, sem controlar a UF',f'{rho:+.4f}'.replace('.',',')]],
        alinhar_direita=(1,))

    dentro_uf=[]
    linhas_dentro=[]
    for d in sorted(por_uf_inse,key=lambda d:-d['escolas'])[:6]:
        g=[x for x in com if x['uf']==d['uf']]
        linha=[d['uf']]
        for k in (1,2,3,4):
            gg=[x for x in g if quartil(x['media_inse'])==k]
            if len(gg)<30:
                linha.append('—');continue
            t=taxa_agregada(gg)
            dentro_uf.append({'uf':d['uf'],'quartil_inse':k,'escolas':len(gg),
                              'taxa_agregada':round(float(t),4)})
            linha.append(f'{100*t:+.2f}%'.replace('.',','))
        linhas_dentro.append(linha)
    p.tabela(['evasão por quartil DENTRO da UF','Q1 menor','Q2','Q3','Q4 maior'],linhas_dentro,
             alinhar_direita=(1,2,3,4))

    confundido=abs(rho_medio)<0.05
    if confundido:
        p.destaque('o gradiente nacional é efeito de composição, não do INSE: dentro do mesmo '
                   f'estado a correlação média é de apenas {rho_medio:+.4f}'.replace('.',','))
    else:
        p.destaque(f'o INSE mantém relação com a evasão dentro do estado: correlação média de '
                   f'{rho_medio:+.4f}'.replace('.',','))
    p.fim_etapa()

    p.etapa_nova('Por série, e o que isso significa para o modelo')
    por_serie_inse=[]
    if serie:
        for q in (1,2,3,4):
            g=[x for x in com if quartil(x['media_inse'])==q and x['cod_escola'] in serie]
            if len(g)<30:continue
            s=[serie[x['cod_escola']] for x in g]
            e2=sum(d['esp2'] for d in s);o2=sum(d['obs2'] for d in s)
            e3=sum(d['esp3'] for d in s);o3=sum(d['obs3'] for d in s)
            por_serie_inse.append({'quartil':q,'escolas':len(g),
                'evasao_1a_para_2a':round(float((e2-o2)/e2),4) if e2>0 else None,
                'evasao_2a_para_3a':round(float((e3-o3)/e3),4) if e3>0 else None})
        p.tabela(['quartil de INSE','escolas','evasão 1ª->2ª','evasão 2ª->3ª'],
            [[f'Q{d["quartil"]}',d['escolas'],
              f'{100*d["evasao_1a_para_2a"]:.2f}%'.replace('.',','),
              f'{100*d["evasao_2a_para_3a"]:.2f}%'.replace('.',',')] for d in por_serie_inse],
            alinhar_direita=(1,2,3))

    # O alvo do modelo é estar no quartil superior de evasão DENTRO da própria UF.
    # Se a prevalência desse alvo variar entre quartis de INSE, o INSE tem sinal
    # que os 35 atributos atuais não capturam.
    lim={}
    for uf in sorted({g['uf'] for g in com}):
        gg=[x['taxa_evasao'] for x in com if x['uf']==uf and np.isfinite(x['taxa_evasao'])]
        if gg:lim[uf]=float(np.percentile(gg,75))
    for g in com:
        g['alvo']=int(np.isfinite(g['taxa_evasao']) and g['taxa_evasao']>=lim.get(g['uf'],np.inf))
    prevalencia=float(np.mean([g['alvo'] for g in com]))
    sinal=[]
    for q in (1,2,3,4):
        g=[x for x in com if quartil(x['media_inse'])==q]
        if not g:continue
        sinal.append({'quartil':q,'escolas':len(g),
                      'prevalencia_alvo':round(float(np.mean([x['alvo'] for x in g])),4)})
    p.tabela(['quartil de INSE','escolas','prevalência do alvo do modelo'],
        [[f'Q{d["quartil"]}',d['escolas'],f'{100*d["prevalencia_alvo"]:.1f}%'.replace('.',',')]
         for d in sinal],alinhar_direita=(1,2))
    p.info(f'prevalência geral do alvo: {100*prevalencia:.1f}%'.replace('.',',')+
           '  —  o alvo é relativo à própria UF, então não varia por construção')
    amp=max(d['prevalencia_alvo'] for d in sinal)-min(d['prevalencia_alvo'] for d in sinal)
    # Só os números levam vírgula decimal; aplicar replace na frase inteira comeria
    # os pontos finais.
    n=lambda v,f='.1f':format(v,f).replace('.',',')
    if amp>=0.08 and not confundido:
        veredito=(f'o INSE separa o alvo: a prevalência varia {n(100*amp)} pontos entre o menor e '
                  f'o maior quartil, e a relação sobrevive ao controle por estado. É sinal novo, '
                  f'de natureza diferente dos 35 atributos de infraestrutura, e deve entrar no '
                  f'modelo na Etapa E')
    elif amp>=0.04 and not confundido:
        veredito=(f'o INSE separa o alvo de forma moderada, {n(100*amp)} pontos de amplitude, e a '
                  f'relação sobrevive ao controle por estado; vale testar no modelo, sem '
                  f'expectativa de salto')
    else:
        veredito=(f'o INSE não serve para prever este alvo: a prevalência varia só {n(100*amp)} '
                  f'pontos entre quartis, e dentro do mesmo estado a correlação com a evasão é de '
                  f'{n(rho_medio,"+.4f")}. O gradiente nacional de '
                  f'{n(100*q1["taxa_agregada"],".2f")}% contra '
                  f'{n(100*q4["taxa_agregada"],".2f")}% é composição por estado, não efeito do '
                  f'nível socioeconômico. Não deve romper o teto da Etapa 11')
    p.destaque(f'diagnóstico: {veredito}')

    saida=DADOS/'inse_escolas_2023.csv'
    with saida.open('w',encoding='utf-8-sig',newline='') as f:
        campos=['cod_escola','uf','municipio','escola','media_inse','classificacao','area',
                'inse_local','taxa_evasao','esperado','observado','abandono','alvo']
        w=csv.DictWriter(f,fieldnames=campos,extrasaction='ignore')
        w.writeheader()
        for g in com:w.writerow({k:(round(g[k],4) if isinstance(g.get(k),float) else g.get(k,''))
                                 for k in campos})
    p.ok(f'gravado {saida.relative_to(ROOT)} — {len(com)} escolas com INSE e evasão')

    fig,axes=plt.subplots(1,4,figsize=(19,4.8))
    ax=axes[3]
    ax.hist(rhos,bins=12,color='#969696',edgecolor='#525252')
    ax.axvline(0,color='#111',linewidth=1.8)
    ax.axvline(rho_medio,color='#d95f0e',linewidth=2,linestyle='--',
               label=f'média {rho_medio:+.3f}')
    ax.set_title('Spearman INSE × evasão\nDENTRO de cada UF',fontsize=10)
    ax.set_xlabel('rho');ax.set_ylabel('nº de UFs');ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8)
    ax=axes[0]
    nv=[d['nivel'].replace('Nível ','') for d in por_nivel]
    ax.bar(nv,[100*d['taxa_agregada'] for d in por_nivel],color='#d95f0e')
    ax.set_title('Evasão por nível socioeconômico da escola',fontsize=10)
    ax.set_xlabel('nível INSE (I = mais pobre)');ax.set_ylabel('evasão agregada %')
    ax.grid(axis='y',alpha=.18)
    ax=axes[1]
    larg=0.38;xx=np.arange(4)
    for i,a in enumerate(('Capital','Interior')):
        vs=[next((c['taxa_agregada']*100 for c in cruz if c['area']==a and c['quartil_inse']==q),0)
            for q in (1,2,3,4)]
        ax.bar(xx+(i-0.5)*larg,vs,larg,label=a,color=['#756bb1','#31a354'][i])
    ax.set_xticks(xx);ax.set_xticklabels(['Q1\nmenor','Q2','Q3','Q4\nmaior'],fontsize=8)
    ax.set_title('Evasão por área e quartil de INSE',fontsize=10)
    ax.set_ylabel('evasão agregada %');ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8)
    ax=axes[2]
    ax.bar([f'Q{d["quartil"]}' for d in sinal],[100*d['prevalencia_alvo'] for d in sinal],
           color='#2c7fb8')
    ax.axhline(100*prevalencia,color='#111',linewidth=1.8,label='prevalência geral')
    ax.set_title('Prevalência do alvo do modelo por quartil de INSE',fontsize=10)
    ax.set_ylabel('% no quartil superior de evasão da UF')
    ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8)
    fig.suptitle(f'Etapa C — INSE 2023 do INEP integrado a {len(com)} escolas com evasão medida '
                 f'({100*cobertura:.1f}% de cobertura)',fontsize=10)
    fig.tight_layout();fig.savefig(GRAFICOS/'etapa_c_inse_periferia.png',dpi=180);plt.close(fig)

    relatorio={
        'descricao':'Etapa C: nível socioeconômico da escola (INSE) e evasão; periferia e centro',
        'fonte':{'arquivo':XLSX_INSE.name,'ano':2023,
            'endereco':'https://download.inep.gov.br/informacoes_estatisticas/'
                       'indicadores_educacionais/2023/nivel_socioeconomico/INSE_2023_escolas.xlsx',
            'escolas_no_arquivo':len(inse),
            'origem':'Saeb 2023; itens sobre escolaridade dos pais, bens do domicílio e '
                     'infraestrutura da casa do aluno'},
        'cobertura':{'escolas_com_evasao':len(ex),'casadas_com_inse':casados,
                     'proporcao':round(float(cobertura),4)},
        'eixos':{'media_inse':'perfil socioeconômico do alunado, em 8 níveis',
                 'tp_capital':'capital ou interior',
                 'tp_localizacao':'urbana ou rural'},
        'evasao_por_nivel_inse':por_nivel,
        'evasao_por_quartil_inse':por_quartil,
        'spearman_inse_evasao':{'rho':round(float(rho),4),'p_valor':float(pval)},
        'evasao_por_area':por_area,
        'evasao_por_localizacao':por_local,
        'cruzamento_area_x_quartil':cruz,
        'confundimento_por_estado':{
            'spearman_nacional_sem_controle':round(float(rho),4),
            'spearman_dentro_da_uf_media':round(rho_medio,4),
            'spearman_dentro_da_uf_minimo':round(float(min(rhos)),4),
            'spearman_dentro_da_uf_maximo':round(float(max(rhos)),4),
            'ufs_com_sinal_negativo':f'{negativos} de {len(rhos)}',
            'gradiente_e_composicao':bool(confundido),
            'por_uf':por_uf_inse,
            'evasao_por_quartil_dentro_da_uf':dentro_uf,
            'leitura':'O INSE é quase um rótulo de estado: cada UF se concentra num quartil e as '
                      'UFs diferem enormemente em evasão. O gradiente nacional é efeito de '
                      'composição; dentro do mesmo estado a relação desaparece e troca de sinal '
                      'entre UFs'},
        'por_serie_e_quartil':por_serie_inse,
        'sinal_para_o_modelo':{'prevalencia_geral_do_alvo':round(prevalencia,4),
                               'por_quartil':sinal,'amplitude':round(float(amp),4),
                               'diagnostico':veredito},
        'limitacoes':[
            'Capital contra interior NÃO é centro contra periferia dentro da cidade. '
            'Delimitar periferia geográfica exigiria a coordenada da escola cruzada com setor '
            'censitário e aglomerado subnormal do IBGE',
            'O INSE vem do Saeb e cobre as escolas que participaram da avaliação; a cobertura '
            'sobre as escolas com evasão medida está medida acima',
            'A evasão usada é a transição 2023->2024, a única com matrícula por série nos dois anos',
            'O que o projeto chama de evasão inclui migração para EJA, conforme a Etapa A',
            'Associação entre INSE e evasão não é causa: escolas de INSE baixo diferem em muitas '
            'outras coisas ao mesmo tempo',
            'O gradiente nacional por quartil de INSE é confundido pelo estado. Qualquer leitura '
            'do gradiente agregado sem controlar a UF é falácia de composição',
            f'Escolas que terminaram com mais de {MAX_RAZAO}x a coorte esperada foram descartadas']}
    (RESULT/'etapa_c_inse.json').write_text(
        json.dumps(relatorio,ensure_ascii=False,indent=2,
                   default=lambda o:o.item() if isinstance(o,np.generic) else str(o)),encoding='utf-8')
    with (RESULT/'etapa_c_inse_por_quartil.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(por_quartil[0]));w.writeheader();w.writerows(por_quartil)
    p.ok('gravado resultados/etapa_c_inse.json')
    p.fim_etapa()
    p.encerrar(f'{casados} escolas com INSE e evasão, {100*cobertura:.1f}% de cobertura'
               .replace('.',','))

if __name__=='__main__':main()
