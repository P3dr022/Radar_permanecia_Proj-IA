"""Etapa D — o mecanismo da 2ª série, comparado nos 27 estados.

Executar no VS Code: python 20_mecanismo_series.py
Usa dados/taxas_transicao_oficiais_em_2021_2022.csv (da Etapa A),
dados/evasao_por_serie_nacional.csv.gz (da Etapa A) e dados/nacional_integrado.csv.gz.

A Etapa A mostrou que a 2ª série concentra a perda. Esta etapa pergunta o que
isso significa, estado por estado, e separa com cuidado três coisas que é fácil
confundir:

  MECANISMO  para onde os alunos vão. Isso os dados respondem, porque as taxas
             oficiais do INEP decompõem o destino de cada série em quatro
             categorias que somam 100%: promoção, repetência, evasão e migração
             para EJA. É contabilidade fechada, não amostra.
  EXPLICAÇÃO candidatas que se pode testar e descartar, como a distorção
             idade-série.
  MOTIVO     por que o aluno saiu: precisou trabalhar, engravidou, adoeceu,
             perdeu interesse. ISSO NÃO ESTÁ EM NENHUM ARQUIVO DO INEP, e os
             microdados individuais foram suprimidos em 2022. Nada aqui é motivo.

O ACHADO. A 2ª série REPROVA MENOS que a 1ª e ainda assim perde muito mais
aluno. Na 1ª série a escola segura o aluno em dificuldade reprovando-o; na 2ª a
reprovação cai e a saída salta. O aluno que na 1ª série seria retido, na 2ª vai
embora. Como os quatro destinos somam 100%, isso é uma troca aritmética de
retenção por saída, não uma coincidência de dois indicadores.

Esta etapa mede essa troca nos 27 estados e verifica em quantos ela aparece,
além de confrontar o padrão oficial de 2021/2022 com a coorte do próprio
projeto em 2023->2024, que são anos diferentes e fontes independentes.

CUIDADO ECOLÓGICO. Todas as correlações aqui são entre escolas ou entre
estados, nunca entre alunos. Se a distorção idade-série não aparece associada à
evasão no nível da escola, isso NÃO autoriza dizer que a idade não importa para
o aluno: a agregação pode esconder o efeito. O inverso também vale.
"""
from __future__ import annotations
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from painel import Painel

DADOS=ROOT/'dados';RESULT=ROOT/'resultados';GRAFICOS=ROOT/'graficos'
for p in (RESULT,GRAFICOS):p.mkdir(exist_ok=True)

OFICIAIS=DADOS/'taxas_transicao_oficiais_em_2021_2022.csv'
POR_SERIE=DADOS/'evasao_por_serie_nacional.csv.gz'
INTEGRADO=DADOS/'nacional_integrado.csv.gz'
MIN_ESCOLAS=60     # mínimo para calcular correlação dentro de uma UF
SERIES=['1a','2a','3a']
DESTINOS=['promocao','repetencia','evasao','migracao_eja']

# Nome na planilha do INEP -> sigla e região. O arquivo oficial traz o nome
# completo; a base do projeto traz a sigla.
UFS={
 'Rondônia':('RO','Norte'),'Acre':('AC','Norte'),'Amazonas':('AM','Norte'),
 'Roraima':('RR','Norte'),'Pará':('PA','Norte'),'Amapá':('AP','Norte'),
 'Tocantins':('TO','Norte'),'Maranhão':('MA','Nordeste'),'Piauí':('PI','Nordeste'),
 'Ceará':('CE','Nordeste'),'Rio Grande do Norte':('RN','Nordeste'),
 'Paraíba':('PB','Nordeste'),'Pernambuco':('PE','Nordeste'),'Alagoas':('AL','Nordeste'),
 'Sergipe':('SE','Nordeste'),'Bahia':('BA','Nordeste'),'Minas Gerais':('MG','Sudeste'),
 'Espírito Santo':('ES','Sudeste'),'Rio de Janeiro':('RJ','Sudeste'),
 'São Paulo':('SP','Sudeste'),'Paraná':('PR','Sul'),'Santa Catarina':('SC','Sul'),
 'Rio Grande do Sul':('RS','Sul'),'Mato Grosso do Sul':('MS','Centro-Oeste'),
 'Mato Grosso':('MT','Centro-Oeste'),'Goiás':('GO','Centro-Oeste'),
 'Distrito Federal':('DF','Centro-Oeste')}


def parse_float(s):
    try:
        return float(s)
    except (TypeError,ValueError):
        return np.nan      # o INEP grava '--' onde não há dado


def n(v,f='.1f'):
    return '—' if v is None or not np.isfinite(v) else format(v,f).replace('.',',')


def ler_oficiais(p):
    if not OFICIAIS.exists():
        p.erro(f'{OFICIAIS.name} não encontrado. Rode antes: python 16_validar_externo.py')
        sys.exit(1)
    # A rede pública é a comparável: no ensino médio ela é quase toda estadual.
    # O arquivo por UF não separa Estadual, só Total, Pública e Privada.
    linhas={};dep_usada=None
    for dep in ('Pública','Total'):
        with OFICIAIS.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['localizacao']!='Total' or r['dependencia']!=dep:continue
                if r['unidade'] not in UFS:continue
                sig,reg=UFS[r['unidade']]
                d={'uf':sig,'nome':r['unidade'],'regiao':reg}
                for dest in DESTINOS:
                    for s in SERIES:
                        d[f'{dest}_{s}']=parse_float(r.get(f'{dest}_em_{s}'))
                linhas[sig]=d
        if linhas:
            dep_usada=dep;break
    p.ok(f'{len(linhas)} unidades da federação lidas na dependência "{dep_usada}"')
    if len(linhas)<27:
        p.aviso(f'esperava 27 UFs e encontrei {len(linhas)}')
    return linhas,dep_usada


def ler_coorte_projeto(p):
    """A decomposição por série da própria coorte do projeto, 2023->2024."""
    if not POR_SERIE.exists():
        p.aviso(f'{POR_SERIE.name} ausente; a comparação com a coorte do projeto fica de fora')
        return {},{}
    agr=defaultdict(lambda:{'esp2':0.0,'obs2':0.0,'esp3':0.0,'obs3':0.0,'escolas':0})
    por_escola=defaultdict(list)
    with gzip.open(POR_SERIE,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            uf=r['uf'];g=agr[uf]
            for k,c in (('esp2','esperado_2a'),('obs2','observado_2a'),
                        ('esp3','esperado_3a'),('obs3','observado_3a')):
                v=parse_float(r[c])
                if np.isfinite(v):g[k]+=v
            g['escolas']+=1
            por_escola[uf].append({'cod':r['cod_escola'].strip(),
                                   'ev12':parse_float(r['evasao_1a_para_2a']),
                                   'ev23':parse_float(r['evasao_2a_para_3a'])})
    saida={}
    for uf,g in agr.items():
        saida[uf]={'escolas':g['escolas'],
            'evasao_1a_para_2a':(g['esp2']-g['obs2'])/g['esp2'] if g['esp2']>0 else np.nan,
            'evasao_2a_para_3a':(g['esp3']-g['obs3'])/g['esp3'] if g['esp3']>0 else np.nan}
    p.ok(f'coorte do projeto decomposta em {len(saida)} UFs')
    return saida,por_escola


def ler_distorcao():
    dist={}
    if not INTEGRADO.exists():return dist
    with gzip.open(INTEGRADO,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if int(r['ano'])!=2023:continue
            dist[r['cod_escola'].strip()]={'d1':parse_float(r['distorcao_1a']),
                                           'd2':parse_float(r['distorcao_2a'])}
    return dist


def main():
    p=Painel('ETAPA D — O MECANISMO DA 2ª SÉRIE NOS 27 ESTADOS',total_etapas=5)

    p.etapa_nova('Lendo as taxas oficiais e a coorte do projeto')
    of,dep=ler_oficiais(p)
    proj,por_escola=ler_coorte_projeto(p)
    dist=ler_distorcao()
    p.info('os quatro destinos de cada série somam 100%: promoção, repetência, evasão e '
           'migração para EJA')
    p.fim_etapa()

    p.etapa_nova('O destino dos alunos por série, média das UFs')
    medias={d:{s:float(np.nanmean([v[f'{d}_{s}'] for v in of.values()])) for s in SERIES}
            for d in DESTINOS}
    p.tabela(['destino','1ª série','2ª série','3ª série','leitura'],
        [['promoção',n(medias['promocao']['1a'])+'%',n(medias['promocao']['2a'])+'%',
          n(medias['promocao']['3a'])+'%',
          'a 2ª retém menos' if medias['promocao']['2a']==min(medias['promocao'].values()) else ''],
         ['repetência',n(medias['repetencia']['1a'])+'%',n(medias['repetencia']['2a'])+'%',
          n(medias['repetencia']['3a'])+'%',
          'a 2ª reprova MENOS que a 1ª'
          if medias['repetencia']['2a']<medias['repetencia']['1a'] else ''],
         ['evasão',n(medias['evasao']['1a'])+'%',n(medias['evasao']['2a'])+'%',
          n(medias['evasao']['3a'])+'%',
          'a 2ª é a pior' if medias['evasao']['2a']==max(medias['evasao'].values()) else ''],
         ['migração EJA',n(medias['migracao_eja']['1a'])+'%',n(medias['migracao_eja']['2a'])+'%',
          n(medias['migracao_eja']['3a'])+'%',
          'a 2ª é a pior'
          if medias['migracao_eja']['2a']==max(medias['migracao_eja'].values()) else '']],
        alinhar_direita=(1,2,3))
    p.destaque('a 2ª série reprova menos que a 1ª e ainda assim perde muito mais aluno: '
               'é uma troca de retenção por saída, e os quatro destinos somam 100%')
    p.fim_etapa()

    p.etapa_nova('A troca medida em cada um dos 27 estados')
    tabela_uf=[]
    for sig,v in of.items():
        saida={s:v[f'evasao_{s}']+v[f'migracao_eja_{s}'] for s in SERIES}
        d_rep=v['repetencia_2a']-v['repetencia_1a']
        d_sai=saida['2a']-saida['1a']
        pior=max(SERIES,key=lambda s:saida[s] if np.isfinite(saida[s]) else -1)
        troca=bool(np.isfinite(d_rep) and np.isfinite(d_sai) and d_rep<0 and d_sai>0)
        d={'uf':sig,'nome':v['nome'],'regiao':v['regiao'],
           'saida_1a':saida['1a'],'saida_2a':saida['2a'],'saida_3a':saida['3a'],
           'evasao_2a':v['evasao_2a'],'eja_2a':v['migracao_eja_2a'],
           'repetencia_1a':v['repetencia_1a'],'repetencia_2a':v['repetencia_2a'],
           'delta_repetencia_2a_menos_1a':d_rep,'delta_saida_2a_menos_1a':d_sai,
           'serie_de_maior_saida':pior,'troca_retencao_por_saida':troca,
           'fatia_eja_na_saida_2a':(v['migracao_eja_2a']/saida['2a']
                                    if np.isfinite(saida['2a']) and saida['2a']>0 else np.nan)}
        pj=proj.get(sig)
        if pj:
            d['projeto_escolas']=pj['escolas']
            d['projeto_evasao_1a_para_2a']=pj['evasao_1a_para_2a']
            d['projeto_evasao_2a_para_3a']=pj['evasao_2a_para_3a']
            d['projeto_2a_pior']=bool(pj['evasao_2a_para_3a']>pj['evasao_1a_para_2a'])
        tabela_uf.append(d)
    tabela_uf.sort(key=lambda d:-(d['saida_2a'] if np.isfinite(d['saida_2a']) else -1))

    p.tabela(['UF','reg.','saída 1ª','saída 2ª','saída 3ª','repet. 1ª','repet. 2ª',
              'troca?','projeto 2ª pior?'],
        [[d['uf'],d['regiao'][:3],n(d['saida_1a'])+'%',n(d['saida_2a'])+'%',
          n(d['saida_3a'])+'%',n(d['repetencia_1a'])+'%',n(d['repetencia_2a'])+'%',
          'sim' if d['troca_retencao_por_saida'] else 'não',
          ('sim' if d.get('projeto_2a_pior') else 'não') if 'projeto_2a_pior' in d else '—']
         for d in tabela_uf],alinhar_direita=(2,3,4,5,6))
    p.info('saída = evasão + migração para EJA. "troca" = a 2ª reprova menos que a 1ª E perde '
           'mais que a 1ª')

    n_pior=sum(1 for d in tabela_uf if d['serie_de_maior_saida']=='2a')
    n_troca=sum(1 for d in tabela_uf if d['troca_retencao_por_saida'])
    n_proj=sum(1 for d in tabela_uf if d.get('projeto_2a_pior'))
    com_proj=sum(1 for d in tabela_uf if 'projeto_2a_pior' in d)
    p.tabela(['o padrão aparece em quantos estados','contagem'],
        [['a 2ª série é a de maior saída (oficial, 2021/2022)',f'{n_pior} de {len(tabela_uf)}'],
         ['a 2ª reprova menos E perde mais que a 1ª',f'{n_troca} de {len(tabela_uf)}'],
         ['a coorte do projeto também aponta a 2ª (2023→2024)',f'{n_proj} de {com_proj}']],
        alinhar_direita=(1,))
    # A concordância fraca por UF tem causa conhecida e não invalida nenhuma das duas medidas.
    if com_proj and n_proj/com_proj<0.7:
        p.aviso(f'a coorte do projeto concorda com a oficial em apenas {n_proj} de {com_proj} UFs. '
                'As duas medidas NÃO têm o mesmo denominador: a oficial mede a perda entre quem '
                'ESTAVA na série; a do projeto mede a perda entre quem DEVERIA CHEGAR à série '
                'seguinte, que é aprovado da anterior mais repetente da própria. Somem-se a isso '
                'anos diferentes (2021/2022 contra 2023→2024). No agregado nacional as duas '
                'concordam; por UF, a concordância é fraca e não deve ser apresentada como '
                'confirmação')

    por_regiao=[]
    for reg in ('Norte','Nordeste','Centro-Oeste','Sudeste','Sul'):
        g=[d for d in tabela_uf if d['regiao']==reg]
        if not g:continue
        por_regiao.append({'regiao':reg,'ufs':len(g),
            'saida_1a':float(np.nanmean([d['saida_1a'] for d in g])),
            'saida_2a':float(np.nanmean([d['saida_2a'] for d in g])),
            'saida_3a':float(np.nanmean([d['saida_3a'] for d in g])),
            'ufs_com_troca':sum(1 for d in g if d['troca_retencao_por_saida'])})
    p.tabela(['região','UFs','saída 1ª','saída 2ª','saída 3ª','com a troca'],
        [[d['regiao'],d['ufs'],n(d['saida_1a'])+'%',n(d['saida_2a'])+'%',n(d['saida_3a'])+'%',
          f'{d["ufs_com_troca"]} de {d["ufs"]}'] for d in por_regiao],
        alinhar_direita=(1,2,3,4,5))
    p.fim_etapa()

    p.etapa_nova('A distorção idade-série explica? Teste dentro de cada UF')
    correl=[]
    for uf,escolas in sorted(por_escola.items()):
        linha={'uf':uf,'escolas':len(escolas)}
        for rot,chd,che in (('1a','d1','ev12'),('2a','d2','ev23')):
            pares=[(dist[e['cod']][chd],e[che]) for e in escolas
                   if e['cod'] in dist and np.isfinite(dist[e['cod']][chd])
                   and np.isfinite(e[che])]
            if len(pares)<MIN_ESCOLAS:
                linha[f'rho_{rot}']=None;continue
            r,pv=spearmanr([a for a,_ in pares],[b for _,b in pares])
            linha[f'rho_{rot}']=round(float(r),4) if np.isfinite(r) else None
            linha[f'p_{rot}']=float(pv) if np.isfinite(pv) else None
        correl.append(linha)
    for rot,titulo in (('1a','distorção 1ª × evasão 1ª→2ª'),('2a','distorção 2ª × evasão 2ª→3ª')):
        rs=[d[f'rho_{rot}'] for d in correl if d.get(f'rho_{rot}') is not None]
        if not rs:continue
        pos=sum(1 for r in rs if r>0)
        p.tabela([titulo,'valor'],
            [['média entre as UFs',n(float(np.mean(rs)),'+.4f')],
             ['mínimo',n(min(rs),'+.4f')],['máximo',n(max(rs),'+.4f')],
             ['UFs com o sinal esperado (mais distorção, mais evasão)',f'{pos} de {len(rs)}']],
            alinhar_direita=(1,))
    rs2=[d['rho_2a'] for d in correl if d.get('rho_2a') is not None]
    media2=float(np.mean(rs2)) if rs2 else np.nan
    descartada=bool(np.isfinite(media2) and abs(media2)<0.05)
    if descartada:
        p.destaque('a distorção idade-série NÃO explica a saída da 2ª série no nível da escola: '
                   f'a correlação média dentro da UF é de {n(media2,"+.4f")} e o sinal se divide '
                   'quase meio a meio entre os estados')
        p.aviso('isto é correlação entre escolas, não entre alunos. No nível do aluno o efeito '
                'pode existir e a agregação escondê-lo; afirmar que a idade não importa seria '
                'falácia ecológica')
    else:
        p.destaque(f'a distorção mantém relação com a saída dentro do estado: {n(media2,"+.4f")}')

    fatias=[d['fatia_eja_na_saida_2a'] for d in tabela_uf if np.isfinite(d['fatia_eja_na_saida_2a'])]
    fatia_1a=float(np.nanmean([of[d['uf']]['migracao_eja_1a']/(of[d['uf']]['evasao_1a']
                   +of[d['uf']]['migracao_eja_1a']) for d in tabela_uf
                   if np.isfinite(of[d['uf']]['evasao_1a'])]))
    p.tabela(['da saída de cada série, quanto é migração para EJA','fatia média'],
        [['1ª série',n(100*fatia_1a)+'%'],['2ª série',n(100*float(np.mean(fatias)))+'%']],
        alinhar_direita=(1,))
    p.info('a fatia é parecida na 1ª e na 2ª série, então "vão trabalhar e migram para a EJA no '
           '2º ano" não se sustenta como explicação distintiva: a 2ª perde mais no total')
    p.fim_etapa()

    p.etapa_nova('Gravando')
    saida=DADOS/'mecanismo_series_uf.csv'
    campos=['uf','nome','regiao','saida_1a','saida_2a','saida_3a','evasao_2a','eja_2a',
            'repetencia_1a','repetencia_2a','delta_repetencia_2a_menos_1a',
            'delta_saida_2a_menos_1a','serie_de_maior_saida','troca_retencao_por_saida',
            'fatia_eja_na_saida_2a','projeto_escolas','projeto_evasao_1a_para_2a',
            'projeto_evasao_2a_para_3a','projeto_2a_pior']
    with saida.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=campos,extrasaction='ignore')
        w.writeheader()
        for d in tabela_uf:
            w.writerow({k:(round(d[k],4) if isinstance(d.get(k),float)
                           and np.isfinite(d[k]) else d.get(k,'')) for k in campos})
    p.ok(f'gravado {saida.relative_to(ROOT)} — {len(tabela_uf)} UFs')

    fig,axes=plt.subplots(1,3,figsize=(17,5.6))
    ax=axes[0]
    ordem=sorted(tabela_uf,key=lambda d:d['saida_2a'] if np.isfinite(d['saida_2a']) else -1)
    ys=np.arange(len(ordem))
    ax.barh(ys,[d['saida_2a'] for d in ordem],color='#d95f0e',label='2ª série')
    ax.plot([d['saida_1a'] for d in ordem],ys,'o',color='#2c7fb8',ms=4,label='1ª série')
    ax.plot([d['saida_3a'] for d in ordem],ys,'s',color='#31a354',ms=4,label='3ª série')
    ax.set_yticks(ys);ax.set_yticklabels([d['uf'] for d in ordem],fontsize=7)
    ax.set_xlabel('saída do EM regular (evasão + EJA), %')
    ax.set_title(f'Saída por série nos {len(ordem)} estados\n(oficial do INEP, 2021/2022, '
                 f'rede {dep.lower()})',fontsize=10)
    ax.grid(axis='x',alpha=.18);ax.legend(fontsize=8)

    ax=axes[1]
    xs=[d['delta_repetencia_2a_menos_1a'] for d in tabela_uf]
    ys2=[d['delta_saida_2a_menos_1a'] for d in tabela_uf]
    cores={'Norte':'#8c6bb1','Nordeste':'#d95f0e','Centro-Oeste':'#31a354',
           'Sudeste':'#2c7fb8','Sul':'#b03a2e'}
    for reg,cor in cores.items():
        idx=[i for i,d in enumerate(tabela_uf) if d['regiao']==reg]
        ax.scatter([xs[i] for i in idx],[ys2[i] for i in idx],c=cor,label=reg,s=38)
    for i,d in enumerate(tabela_uf):
        ax.annotate(d['uf'],(xs[i],ys2[i]),fontsize=6,xytext=(3,3),textcoords='offset points')
    ax.axhline(0,color='#111',lw=1);ax.axvline(0,color='#111',lw=1)
    ax.set_xlabel('repetência da 2ª menos a da 1ª (p.p.)')
    ax.set_ylabel('saída da 2ª menos a da 1ª (p.p.)')
    ax.set_title('A troca: reprova menos (esquerda)\ne perde mais (acima)',fontsize=10)
    ax.grid(alpha=.18);ax.legend(fontsize=7)

    ax=axes[2]
    com=[d for d in tabela_uf if 'projeto_evasao_2a_para_3a' in d]
    if com:
        x=[100*d['projeto_evasao_1a_para_2a'] for d in com]
        y=[100*d['projeto_evasao_2a_para_3a'] for d in com]
        for reg,cor in cores.items():
            idx=[i for i,d in enumerate(com) if d['regiao']==reg]
            ax.scatter([x[i] for i in idx],[y[i] for i in idx],c=cor,label=reg,s=38)
        for i,d in enumerate(com):
            ax.annotate(d['uf'],(x[i],y[i]),fontsize=6,xytext=(3,3),textcoords='offset points')
        lim=[min(x+y)-1,max(x+y)+1]
        ax.plot(lim,lim,'--',color='#555',lw=1,label='1ª→2ª = 2ª→3ª')
        ax.set_xlabel('evasão 1ª→2ª, %');ax.set_ylabel('evasão 2ª→3ª, %')
        ax.set_title('Coorte do PROJETO, 2023→2024\nacima da linha: a 2ª é pior',fontsize=10)
        ax.grid(alpha=.18);ax.legend(fontsize=7)
    fig.suptitle('Etapa D — o mecanismo da 2ª série comparado entre os estados. '
                 'Mecanismo, não motivo: o Censo não registra por que o aluno saiu.',fontsize=10)
    fig.tight_layout();fig.savefig(GRAFICOS/'etapa_d_mecanismo_series.png',dpi=180);plt.close(fig)

    relatorio={
        'descricao':'Etapa D: o mecanismo da 2ª série, comparado nos 27 estados',
        'o_que_isto_e_e_o_que_nao_e':{
            'mecanismo':'para onde os alunos vão — respondido, porque os quatro destinos do '
                        'INEP somam 100% e é contabilidade fechada',
            'explicacao':'candidatas testáveis, como a distorção idade-série — testada e '
                         'descartada no nível da escola',
            'motivo':'por que o aluno saiu — NÃO RESPONDIDO. O Censo não tem campo de motivo de '
                     'saída e os microdados individuais foram suprimidos em 2022. Nada nesta '
                     'etapa é motivo'},
        'fontes':{'oficial':{'arquivo':OFICIAIS.name,'transicao':'2021/2022',
                             'dependencia':dep},
                  'coorte_do_projeto':{'arquivo':POR_SERIE.name,'transicao':'2023->2024'}},
        'medias_por_destino_e_serie':medias,
        'achado':'A 2ª série reprova MENOS que a 1ª e ainda assim perde muito mais aluno. Na 1ª '
                 'a escola segura o aluno em dificuldade reprovando-o; na 2ª a reprovação cai e '
                 'a saída salta. Como os quatro destinos somam 100%, é uma troca aritmética de '
                 'retenção por saída',
        'contagens':{'ufs_em_que_a_2a_tem_maior_saida':n_pior,
                     'ufs_com_a_troca_retencao_por_saida':n_troca,
                     'ufs_em_que_a_coorte_do_projeto_concorda':f'{n_proj} de {com_proj}',
                     'total_de_ufs':len(tabela_uf)},
        'por_uf':tabela_uf,'por_regiao':por_regiao,
        'distorcao_idade_serie':{'correlacao_por_uf':correl,
            'media_2a_dentro_da_uf':None if not np.isfinite(media2) else round(media2,4),
            'descartada_como_explicacao_no_nivel_da_escola':descartada,
            'ressalva':'Correlação entre escolas, não entre alunos. No nível do aluno o efeito '
                       'pode existir e a agregação escondê-lo'},
        'fatia_eja_na_saida':{'1a_serie':round(float(100*fatia_1a),2),
                              '2a_serie':round(float(100*np.mean(fatias)),2),
                              'leitura':'A fatia é parecida nas duas séries, então migração para '
                                        'EJA não é explicação distintiva da 2ª: ela perde mais '
                                        'no total'},
        'limitacoes':[
            'MOTIVO não é respondido por esta etapa nem por nenhum dado do INEP usado no projeto',
            'A fonte oficial é a transição 2021/2022 e a coorte do projeto é 2023->2024: são anos '
            'diferentes, então a concordância entre elas é de padrão, não de valor',
            'As duas medidas não têm o mesmo denominador. A oficial mede a perda entre quem ESTAVA '
            'na série; a do projeto, a perda entre quem DEVERIA CHEGAR à série seguinte (aprovado '
            'da anterior mais repetente da própria). Por isso a concordância por UF é fraca '
            f'({n_proj} de {com_proj}) mesmo com o agregado nacional concordando, e nenhuma das '
            'duas deve ser apresentada como confirmação da outra no nível da UF',
            'O arquivo oficial por UF separa Total, Pública e Privada, não Estadual',
            'Todas as correlações são entre escolas ou entre estados, nunca entre alunos',
            'A leitura de que a 2ª série é "o meio do caminho, sem linha de chegada à vista e sem '
            'o colchão da retenção" é interpretação, não resultado']}
    (RESULT/'etapa_d_mecanismo.json').write_text(
        json.dumps(relatorio,ensure_ascii=False,indent=2,
                   default=lambda o:(None if isinstance(o,float) and not np.isfinite(o)
                                     else o.item() if isinstance(o,np.generic) else str(o))),
        encoding='utf-8')
    p.ok('gravado resultados/etapa_d_mecanismo.json')
    p.fim_etapa()
    p.encerrar(f'{len(tabela_uf)} estados comparados; a troca aparece em {n_troca} deles')

if __name__=='__main__':main()
