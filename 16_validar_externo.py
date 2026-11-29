"""Etapa A — validação externa contra as taxas oficiais do INEP e separação da EJA.

Executar no VS Code: python 16_validar_externo.py
Usa originais/tx_transicao_brasil_regioes_ufs_2021_2022.zip e dados/nacional_integrado.csv.gz.

Até aqui o projeto validava a própria conta por um caminho independente
(09_validar_evasao.py, 7 testes), o que mostra que a fórmula está implementada
certo, mas não que ela mede o que diz medir. Esta etapa confronta o resultado
com a fonte oficial e descobre duas coisas.

PRIMEIRA: O INEP PUBLICA TAXA DE EVASÃO, e separa quatro destinos que somam
100% — promoção, repetência, evasão e MIGRAÇÃO PARA EJA. O cálculo do projeto
não tem a categoria EJA: quem sai do ensino médio regular para a educação de
jovens e adultos desaparece da coorte e entra na conta como evadido. Em
Rondônia a migração para EJA no ensino médio é de 4,0%, o dobro da média
nacional da rede estadual, contra uma evasão de 11,8%. Ou seja, cerca de um
quarto do que o projeto chama de evasão são alunos que continuam estudando,
em outra modalidade. Isso não é ajuste fino: é a diferença entre o aluno ter
saído da escola e ter mudado de modalidade.

SEGUNDA: A 2ª SÉRIE É O GARGALO, não a 1ª. No Brasil, rede estadual, a evasão
do ensino médio é de 9,0% na 1ª série, 13,6% na 2ª e 6,0% na 3ª. Em Rondônia,
11,5%, 16,9% e 5,4%. O projeto não distingue série nenhuma no alvo do modelo.

O QUE DÁ E O QUE NÃO DÁ PARA VALIDAR. As taxas oficiais vão até a transição
2021/2022 e não existem por escola, apenas por Brasil, região, UF e município.
A matrícula por série do Censo, de que o projeto depende para medir, só existe
a partir de 2023. Então:

  - a transição 2021->2022 de Rondônia, que o projeto reconstrói e apresenta
    como faixa, TEM contraparte oficial e é validável;
  - a transição 2023->2024, que é o número principal do projeto, NÃO tem
    contraparte oficial publicada;
  - a decomposição por série da coorte do projeto é calculável para 2023->2024
    em todo o país, e o padrão entre séries pode ser comparado com o padrão
    oficial de 2021/2022. Isso é comparação de padrão, não validação.

A DECOMPOSIÇÃO POR SÉRIE. A fórmula da Etapa 9 separa exatamente em dois, sem
sobra nem aproximação, porque cada parcela da coorte esperada tem destino certo:

    esperado_2a(t+1) = m1(t)*a1(t) + m2(t)*r2(t)     observado_2a = m2(t+1)
    esperado_3a(t+1) = m2(t)*a2(t) + m3(t)*r3(t)     observado_3a = m3(t+1)

A soma das duas reproduz a conta original: aprovado da 1ª e repetente da 2ª vão
para a 2ª série; aprovado da 2ª e repetente da 3ª vão para a 3ª.
"""
from __future__ import annotations
import csv
import gzip
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lxml import etree as ET

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from painel import Painel

DADOS=ROOT/'dados';RESULT=ROOT/'resultados';GRAFICOS=ROOT/'graficos';ORIG=ROOT/'originais'
for p in (DADOS,RESULT,GRAFICOS):p.mkdir(exist_ok=True)

ZIP_UFS=ORIG/'tx_transicao_brasil_regioes_ufs_2021_2022.zip'
NACIONAL=DADOS/'nacional_integrado.csv.gz'
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
MIN_COORTE=20
# Quatro blocos de 16 colunas, depois de 4 colunas de identificação. Cada bloco
# traz o ensino fundamental (total, anos iniciais, anos finais, 1º ao 9º) e
# depois o ensino médio (total, 1ª, 2ª e 3ª série).
BLOCOS=['promocao','repetencia','evasao','migracao_eja']
SERIES_EF=['total','ai','af','1o','2o','3o','4o','5o','6o','7o','8o','9o']
SERIES_EM=['total','1a','2a','3a']


def colunas():
    nomes=['ano','unidade','localizacao','dependencia']
    for b in BLOCOS:
        nomes+=[f'{b}_ef_{s}' for s in SERIES_EF]
        nomes+=[f'{b}_em_{s}' for s in SERIES_EM]
    return nomes


COLS=colunas()


def parse_float(s):
    try:
        return float(s)
    except (ValueError,TypeError):
        return np.nan


def conferir_md5(z,p):
    """O INEP publica o MD5 de cada planilha dentro do próprio pacote."""
    nomes=z.namelist()
    arq_md5=next((n for n in nomes if Path(n).name.startswith('md5_')),None)
    if arq_md5 is None:
        p.aviso('o pacote não traz arquivo de MD5; conferência não feita')
        return {}
    oficiais={}
    for linha in z.read(arq_md5).decode('utf-8',errors='replace').splitlines():
        partes=linha.split()
        if len(partes)>=2:oficiais[partes[-1].lstrip('*')]=partes[0].lower()
    conferidos={}
    for n in nomes:
        base=Path(n).name
        if base not in oficiais:continue
        calc=hashlib.md5(z.read(n)).hexdigest()
        ok=calc==oficiais[base]
        conferidos[base]=ok
        (p.ok if ok else p.erro)(f'MD5 {"confere" if ok else "DIVERGE"}: {base}')
    return conferidos


def ler_taxas_oficiais(p):
    if not ZIP_UFS.exists():
        p.erro(f'{ZIP_UFS.name} não encontrado em originais/.')
        p.info('Baixe de https://download.inep.gov.br/informacoes_estatisticas/'
               'indicadores_educacionais/taxa_transicao/'
               'tx_transicao_brasil_regioes_ufs_2021_2022.zip')
        p.info('O servidor do INEP não envia o certificado intermediário da cadeia TLS. '
               'Anexe http://secure.globalsign.com/cacert/rnpicpedugr46ovtlsca2025.crt ao '
               'pacote de certificados em vez de desligar a verificação.')
        sys.exit(1)
    with zipfile.ZipFile(ZIP_UFS) as z:
        conferidos=conferir_md5(z,p)
        if conferidos and not all(conferidos.values()):
            p.erro('MD5 divergente; o arquivo pode estar corrompido. Baixe de novo.')
            sys.exit(1)
        membro=next(n for n in z.namelist() if n.endswith('.xlsx') and '~$' not in n)
        bruto=z.read(membro)
    linhas=[]
    with zipfile.ZipFile(__import__('io').BytesIO(bruto)) as z:
        comp=[]
        for _,no in ET.iterparse(z.open('xl/sharedStrings.xml'),events=('end',),tag=NS+'si'):
            comp.append(''.join(no.itertext()));no.clear()
        with z.open('xl/worksheets/sheet1.xml') as fx:
            for _,linha in ET.iterparse(fx,events=('end',),tag=NS+'row'):
                vals=[]
                for c in linha.iter(NS+'c'):
                    v=c.find(NS+'v');t=c.get('t')
                    vals.append('' if v is None else (comp[int(v.text)] if t=='s' else v.text))
                linha.clear()
                if len(vals)<len(COLS) or not vals[1]:continue
                if '/' not in str(vals[0]):continue   # descarta cabeçalhos e rodapés
                linhas.append(dict(zip(COLS,vals[:len(COLS)])))
    p.ok(f'{len(linhas)} linhas de taxas oficiais lidas de {Path(membro).name}')
    return linhas


def gravar_taxas(linhas,p):
    campos=['ano','unidade','localizacao','dependencia']+[f'{b}_em_{s}' for b in BLOCOS for s in SERIES_EM]
    saida=DADOS/'taxas_transicao_oficiais_em_2021_2022.csv'
    with saida.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=campos,extrasaction='ignore')
        w.writeheader();w.writerows(linhas)
    p.ok(f'gravado {saida.relative_to(ROOT)} — só o ensino médio, {len(linhas)} linhas')
    return saida


def achar(linhas,unidade,dependencia,localizacao='Total'):
    alvo=unidade.lower()
    for d in linhas:
        if (d['unidade'].lower()==alvo and d['dependencia']==dependencia
                and d['localizacao']==localizacao):
            return d
    return None


def serie_valores(d,bloco):
    return {s:parse_float(d.get(f'{bloco}_em_{s}')) for s in SERIES_EM}


# ---------------------------------------------------------------- decomposição

def series_mat(r):
    v=[parse_float(r.get(k,'')) for k in ('m_1a','m_2a','m_3a')]
    return v if all(np.isfinite(x) for x in v) and sum(v)>0 else None


def decompor(a,b):
    """Separa a coorte do projeto nas duas transições que a compõem.

    Devolve (esperado_2a, observado_2a, esperado_3a, observado_3a). A soma das
    parcelas reproduz exatamente a conta da Etapa 9.
    """
    mt,ms=series_mat(a),series_mat(b)
    if mt is None or ms is None:return None
    a1=parse_float(a['aprov_1a']);a2=parse_float(a['aprov_2a'])
    r2=parse_float(a['reprov_2a']);r3=parse_float(a['reprov_3a'])
    if any(not np.isfinite(v) for v in (a1,a2,r2,r3)):return None
    esp2=mt[0]*a1/100+mt[1]*r2/100
    esp3=mt[1]*a2/100+mt[2]*r3/100
    return esp2,ms[1],esp3,ms[2]


def carregar_nacional(p):
    base=defaultdict(dict);n=0
    with gzip.open(NACIONAL,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            base[int(r['ano'])][r['cod_escola'].strip()]=r
            n+=1;p.contador(n,'linhas lidas')
    p.contador(-1);p.ok(f'{n} registros escola-ano em {len(base)} anos')
    return base


def main():
    p=Painel('ETAPA A — VALIDAÇÃO EXTERNA E SEPARAÇÃO DA MIGRAÇÃO PARA EJA',total_etapas=5)

    p.etapa_nova('Lendo as taxas oficiais de transição do INEP')
    oficiais=ler_taxas_oficiais(p)
    gravar_taxas(oficiais,p)
    br=achar(oficiais,'Brasil','Estadual')
    ro=achar(oficiais,'Rondônia','Pública') or achar(oficiais,'Rondônia','Total')
    if br is None or ro is None:
        p.erro('não encontrei as linhas de Brasil/Estadual ou Rondônia na planilha')
        sys.exit(1)
    p.info(f'Rondônia lida na dependência "{ro["dependencia"]}": o arquivo por UF separa '
           'Total, Pública e Privada, não Estadual')
    p.fim_etapa()

    p.etapa_nova('O que o INEP diz: evasão e migração para EJA, por série')
    comparativo=[]
    for nome,d in [('Brasil (estadual)',br),(f'Rondônia ({ro["dependencia"].lower()})',ro)]:
        ev=serie_valores(d,'evasao');ej=serie_valores(d,'migracao_eja')
        rep=serie_valores(d,'repetencia');pro=serie_valores(d,'promocao')
        comparativo.append({'unidade':nome,'evasao':ev,'migracao_eja':ej,
                            'repetencia':rep,'promocao':pro})
        p.tabela([nome,'total','1ª série','2ª série','3ª série'],
            [[r,*[f'{v[s]:.1f}%'.replace('.',',') if np.isfinite(v[s]) else '—'
                  for s in SERIES_EM]]
             for r,v in [('promoção',pro),('repetência',rep),('evasão',ev),
                         ('migração EJA',ej)]],alinhar_direita=(1,2,3,4))
    pior=max(['1a','2a','3a'],key=lambda s:serie_valores(ro,'evasao')[s])
    p.destaque(f'a série com maior evasão em Rondônia é a {pior[0]}ª, não a 1ª')
    ev_ro=serie_valores(ro,'evasao');ej_ro=serie_valores(ro,'migracao_eja')
    fatia=ej_ro['total']/(ev_ro['total']+ej_ro['total'])
    p.destaque(f'a migração para EJA responde por {100*fatia:.1f}% de toda a saída do ensino '
               f'médio regular em Rondônia, e o projeto a conta como evasão'.replace('.',','))
    p.fim_etapa()

    p.etapa_nova('Validando a reconstrução de 2021->2022 de Rondônia')
    # A coorte do projeto cobre só as transições que chegam às séries 2 e 3, ou seja
    # vem da 1ª e da 2ª série; a 3ª fica fora, e é justamente a de menor evasão.
    # O comparável oficial é, por série, evasão + migração para EJA, ponderado pela
    # matrícula de 1ª e 2ª série. Para 2021 não existe matrícula por série no Censo,
    # então o peso vem da distribuição de 2023 em Rondônia, e isso fica declarado.
    base=carregar_nacional(p)
    pesos={}
    if 2023 in base:
        m1=m2=0.0
        for r in base[2023].values():
            if r.get('uf')!='RO':continue
            v=series_mat(r)
            if v:m1+=v[0];m2+=v[1]
        if m1+m2>0:pesos={'1a':m1/(m1+m2),'2a':m2/(m1+m2)}
    if not pesos:
        pesos={'1a':0.5,'2a':0.5}
        p.aviso('sem matrícula por série de 2023 para RO; usando peso igual entre 1ª e 2ª')
    saida_regular={s:ev_ro[s]+ej_ro[s] for s in ('1a','2a')}
    comparavel=sum(pesos[s]*saida_regular[s] for s in ('1a','2a'))
    so_evasao=sum(pesos[s]*ev_ro[s] for s in ('1a','2a'))
    p.tabela(['componente oficial (RO, 1ª e 2ª série)','1ª série','2ª série','ponderado'],
        [['evasão',f'{ev_ro["1a"]:.1f}%'.replace('.',','),f'{ev_ro["2a"]:.1f}%'.replace('.',','),
          f'{so_evasao:.1f}%'.replace('.',',')],
         ['migração EJA',f'{ej_ro["1a"]:.1f}%'.replace('.',','),
          f'{ej_ro["2a"]:.1f}%'.replace('.',','),
          f'{comparavel-so_evasao:.1f}%'.replace('.',',')],
         ['saída do EM regular (soma)',f'{saida_regular["1a"]:.1f}%'.replace('.',','),
          f'{saida_regular["2a"]:.1f}%'.replace('.',','),
          f'{comparavel:.1f}%'.replace('.',',')]],alinhar_direita=(1,2,3))
    p.info(f'pesos de série usados: 1ª {100*pesos["1a"]:.1f}%, 2ª {100*pesos["2a"]:.1f}%'
           .replace('.',',')+'  (distribuição de 2023, declarada como aproximação)')

    faixa_projeto=(16.5,18.6)   # README, Etapa 5, RO 2021->2022, apresentada como faixa
    dentro=faixa_projeto[0]<=comparavel<=faixa_projeto[1]
    p.tabela(['confronto','valor'],
        [['faixa estimada pelo projeto',
          f'{faixa_projeto[0]:.1f}% a {faixa_projeto[1]:.1f}%'.replace('.',',')],
         ['comparável oficial do INEP',f'{comparavel:.1f}%'.replace('.',',')],
         ['dentro da faixa?','sim' if dentro else 'não']],alinhar_direita=(1,))
    if dentro:
        p.destaque('a reconstrução do projeto é compatível com a fonte oficial: o valor do INEP '
                   'cai dentro da faixa estimada. Primeira validação externa do projeto')
    else:
        p.destaque(f'a reconstrução NÃO é compatível: o oficial ({comparavel:.1f}%) fica fora da '
                   f'faixa estimada'.replace('.',','))
    p.aviso('o que a faixa mede é saída do ensino médio regular, evasão mais migração para EJA, '
            'e não evasão isolada')
    p.fim_etapa()

    p.etapa_nova('Decompondo a coorte do projeto por série (2023->2024)')
    anos=sorted(base)
    # A matrícula por série precisa existir nos DOIS anos: o Censo só a traz de
    # 2023 em diante, então 2024->2025 tem o ano-base preenchido e o seguinte vazio.
    tem_serie=lambda ano:any(series_mat(r) for r in base[ano].values())
    t=next((a for a in reversed(anos)
            if a+1 in base and tem_serie(a) and tem_serie(a+1)),None)
    if t is None:
        p.erro('nenhuma transição com matrícula por série nos dois anos')
        sys.exit(1)
    p.info(f'transição usada: {t}->{t+1}')
    por_uf=defaultdict(lambda:{'esp2':0.0,'obs2':0.0,'esp3':0.0,'obs3':0.0,'escolas':0})
    linhas_escola=[]
    for cod,a in base[t].items():
        b=base[t+1].get(cod)
        if b is None:continue
        d=decompor(a,b)
        if d is None:continue
        esp2,obs2,esp3,obs3=d
        uf=a.get('uf','')
        g=por_uf[uf]
        g['esp2']+=esp2;g['obs2']+=obs2;g['esp3']+=esp3;g['obs3']+=obs3;g['escolas']+=1
        if esp2+esp3>=MIN_COORTE:
            linhas_escola.append({'ano_base':t,'ano_resultado':t+1,'uf':uf,'cod_escola':cod,
                'escola':a.get('escola',''),'municipio':a.get('municipio',''),
                'esperado_2a':round(esp2,1),'observado_2a':round(obs2,1),
                'esperado_3a':round(esp3,1),'observado_3a':round(obs3,1),
                'evasao_1a_para_2a':round(float(np.clip((esp2-obs2)/esp2,-1,1)),4) if esp2>0 else '',
                'evasao_2a_para_3a':round(float(np.clip((esp3-obs3)/esp3,-1,1)),4) if esp3>0 else ''})
    if not linhas_escola:
        p.erro(f'nenhuma escola com coorte >= {MIN_COORTE} na transição {t}->{t+1}')
        sys.exit(1)
    saida=DADOS/'evasao_por_serie_nacional.csv.gz'
    with gzip.open(saida,'wt',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(linhas_escola[0]));w.writeheader();w.writerows(linhas_escola)
    p.ok(f'gravado {saida.relative_to(ROOT)} — {len(linhas_escola)} escolas com coorte >= {MIN_COORTE}')

    tot=lambda k:sum(g[k] for g in por_uf.values())
    ev2=(tot('esp2')-tot('obs2'))/tot('esp2');ev3=(tot('esp3')-tot('obs3'))/tot('esp3')
    p.tabela(['transição (país, '+f'{t}->{t+1})','coorte esperada','observada','evasão'],
        [['1ª -> 2ª série',f'{tot("esp2"):,.0f}'.replace(',','.'),
          f'{tot("obs2"):,.0f}'.replace(',','.'),f'{100*ev2:.2f}%'.replace('.',',')],
         ['2ª -> 3ª série',f'{tot("esp3"):,.0f}'.replace(',','.'),
          f'{tot("obs3"):,.0f}'.replace(',','.'),f'{100*ev3:.2f}%'.replace('.',',')]],
        alinhar_direita=(1,2,3))
    g_ro=por_uf.get('RO')
    if g_ro and g_ro['esp2']>0 and g_ro['esp3']>0:
        r2=(g_ro['esp2']-g_ro['obs2'])/g_ro['esp2'];r3=(g_ro['esp3']-g_ro['obs3'])/g_ro['esp3']
        p.tabela([f'Rondônia ({t}->{t+1})','evasão'],
            [['1ª -> 2ª série',f'{100*r2:.2f}%'.replace('.',',')],
             ['2ª -> 3ª série',f'{100*r3:.2f}%'.replace('.',',')]],alinhar_direita=(1,))
    maior='2ª -> 3ª' if ev3>ev2 else '1ª -> 2ª'
    concorda=(ev3>ev2)==(ev_ro['2a']>ev_ro['1a'])
    p.destaque(f'na coorte do projeto a transição de maior evasão é {maior}')
    p.info(('o padrão entre séries concorda com o oficial de 2021/2022' if concorda else
            'ATENÇÃO: o padrão entre séries NÃO concorda com o oficial de 2021/2022')+
           ' — anos diferentes, então é comparação de padrão, não validação')
    p.fim_etapa()

    p.etapa_nova('Gravando o relatório')
    por_uf_saida=[]
    for uf,g in sorted(por_uf.items()):
        if g['esp2']<=0 or g['esp3']<=0:continue
        por_uf_saida.append({'uf':uf,'escolas':g['escolas'],
            'evasao_1a_para_2a':round((g['esp2']-g['obs2'])/g['esp2'],4),
            'evasao_2a_para_3a':round((g['esp3']-g['obs3'])/g['esp3'],4)})
    with (RESULT/'etapa_a_evasao_por_serie_uf.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(por_uf_saida[0]));w.writeheader();w.writerows(por_uf_saida)

    fig,axes=plt.subplots(1,2,figsize=(13,4.6))
    ax=axes[0]
    x=np.arange(3);larg=0.38
    ax.bar(x-larg/2,[ev_ro[s] for s in ('1a','2a','3a')],larg,label='evasão',color='#d95f0e')
    ax.bar(x+larg/2,[ej_ro[s] for s in ('1a','2a','3a')],larg,label='migração EJA',color='#2c7fb8')
    ax.set_xticks(x);ax.set_xticklabels(['1ª série','2ª série','3ª série'])
    ax.set_title(f'Rondônia, oficial do INEP, 2021/2022\n(rede {ro["dependencia"].lower()})',fontsize=10)
    ax.set_ylabel('% do ensino médio');ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8)
    ax=axes[1]
    ufs=[d['uf'] for d in por_uf_saida];v2=[100*d['evasao_1a_para_2a'] for d in por_uf_saida]
    v3=[100*d['evasao_2a_para_3a'] for d in por_uf_saida]
    xx=np.arange(len(ufs))
    ax.bar(xx-larg/2,v2,larg,label='1ª -> 2ª',color='#756bb1')
    ax.bar(xx+larg/2,v3,larg,label='2ª -> 3ª',color='#31a354')
    ax.set_xticks(xx);ax.set_xticklabels(ufs,fontsize=7,rotation=90)
    ax.set_title(f'Coorte do projeto por transição de série, {t}->{t+1}',fontsize=10)
    ax.set_ylabel('evasão %');ax.grid(axis='y',alpha=.18);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(GRAFICOS/'etapa_a_validacao_externa.png',dpi=180);plt.close(fig)

    relatorio={
        'descricao':'Etapa A: validação externa contra as taxas oficiais do INEP e separação da EJA',
        'fonte_oficial':{'arquivo':ZIP_UFS.name,'transicao':'2021/2022',
            'endereco':'https://download.inep.gov.br/informacoes_estatisticas/'
                       'indicadores_educacionais/taxa_transicao/'
                       'tx_transicao_brasil_regioes_ufs_2021_2022.zip',
            'niveis_disponiveis':['Brasil','regiões','UFs','municípios'],
            'nivel_escola_disponivel':False,
            'edicao_mais_recente_publicada':'2021/2022'},
        'taxas_oficiais_em':comparativo,
        'achado_eja':{
            'fatia_da_saida_que_e_eja_em_RO':round(float(fatia),4),
            'migracao_eja_em_total_RO':ev_ro and round(float(ej_ro['total']),2),
            'evasao_em_total_RO':round(float(ev_ro['total']),2),
            'conclusao':'o cálculo do projeto não separa migração para EJA da evasão, '
                        'então conta como evadido quem segue estudando em outra modalidade'},
        'achado_series':{
            'oficial_RO_evasao_por_serie':{s:ev_ro[s] for s in SERIES_EM},
            'oficial_RO_eja_por_serie':{s:ej_ro[s] for s in SERIES_EM},
            'serie_de_maior_evasao_oficial':f'{pior[0]}a',
            'coorte_do_projeto':{'transicao':f'{t}->{t+1}',
                'evasao_1a_para_2a':round(float(ev2),4),'evasao_2a_para_3a':round(float(ev3),4),
                'transicao_de_maior_evasao':maior,'padrao_concorda_com_oficial':bool(concorda)}},
        'validacao_2021_2022_RO':{
            'faixa_estimada_pelo_projeto':list(faixa_projeto),
            'comparavel_oficial':round(float(comparavel),2),
            'componente_evasao':round(float(so_evasao),2),
            'componente_migracao_eja':round(float(comparavel-so_evasao),2),
            'pesos_de_serie':{k:round(float(v),4) for k,v in pesos.items()},
            'origem_dos_pesos':'distribuição de matrícula por série de 2023 em RO, usada como '
                               'aproximação porque o Censo não tem matrícula por série em 2021',
            'dentro_da_faixa':bool(dentro)},
        'por_uf':por_uf_saida,
        'limitacoes':[
            'As taxas oficiais vão até 2021/2022; o número principal do projeto, 2023->2024, '
            'não tem contraparte oficial publicada',
            'Não existe arquivo oficial por escola, apenas Brasil, região, UF e município, '
            'então a validação externa por escola é impossível',
            'O arquivo por UF separa Total, Pública e Privada, não Estadual; para Rondônia a '
            f'leitura usou "{ro["dependencia"]}"',
            'A comparação entre a coorte do projeto (2023->2024) e o padrão oficial (2021/2022) '
            'é de padrão entre séries, não validação, porque os anos são diferentes',
            'Os pesos de série de 2021 são aproximados pela distribuição de 2023',
            'Transferência entre escolas continua entrando como evasão no nível da escola']}
    (RESULT/'etapa_a_validacao_externa.json').write_text(
        json.dumps(relatorio,ensure_ascii=False,indent=2,
                   default=lambda o:o.item() if isinstance(o,np.generic) else str(o)),encoding='utf-8')
    p.ok('gravado resultados/etapa_a_validacao_externa.json')
    p.fim_etapa()
    p.encerrar(f'{len(oficiais)} linhas oficiais confrontadas; coorte decomposta em '
               f'{len(linhas_escola)} escolas')

if __name__=='__main__':main()
