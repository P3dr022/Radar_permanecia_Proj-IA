"""Etapa 8 — relatório visual consolidado.

Executar no VS Code: python 14_relatorio.py
Lê o que as etapas anteriores gravaram em resultados/ e monta um arquivo HTML
único, com os gráficos embutidos, que abre em qualquer navegador sem servidor.

Toda métrica aparece ao lado da referência que precisa superar, e os números
estimados aparecem como faixa. Mostrar só o melhor número de cada tabela daria
um relatório mais bonito e uma conclusão errada.
"""
from __future__ import annotations
import base64
import csv
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from painel import Painel

ROOT=Path(__file__).resolve().parent
RESULT=ROOT/'resultados'; GRAFICOS=ROOT/'graficos'; DADOS=ROOT/'dados'
SAIDA=RESULT/'relatorio.html'


def ler_json(nome):
    caminho=RESULT/nome
    return json.loads(caminho.read_text(encoding='utf-8')) if caminho.exists() else None


def ler_csv(caminho):
    caminho=Path(caminho)
    if not caminho.exists():return []
    with caminho.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def imagem(nome):
    caminho=GRAFICOS/nome
    if not caminho.exists():return ''
    b64=base64.b64encode(caminho.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{nome}">'


def pct(v,casas=1):
    return '—' if v is None else f'{100*float(v):.{casas}f}%'.replace('.',',')


def milhar(v):
    return f'{float(v):,.0f}'.replace(',','.')


def num(v,casas=4):
    return '—' if v is None else f'{float(v):.{casas}f}'.replace('.',',')


def tabela(cabecalho,linhas,classes=''):
    th=''.join(f'<th>{c}</th>' for c in cabecalho)
    trs=[]
    for l in linhas:
        destaque=''
        if isinstance(l,dict):
            destaque=f' class="{l.get("classe","")}"';l=l['celulas']
        trs.append(f'<tr{destaque}>'+''.join(f'<td>{c}</td>' for c in l)+'</tr>')
    return f'<table class="{classes}"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def bloco_evasao(ev):
    if not ev:return '<p class="vazio">Execute 08_calcular_evasao.py para gerar esta seção.</p>'
    linhas=[]
    for chave,dados in ev['transicoes_calculadas'].items():
        if 'faixa_estimada' in dados:
            lo,hi=dados['faixa_estimada']
            valor=f'{pct(lo)} a {pct(hi)}'
            tipo='<span class="tag estimada">estimada</span>'
            classe=''
        else:
            valor=f'<strong>{pct(dados["taxa_evasao"])}</strong>'
            tipo='<span class="tag medida">medida</span>'
            classe='destaque'
        linhas.append({'classe':classe,'celulas':[chave.replace('->','→'),valor,tipo,
            f'{dados["escolas"]}',milhar(dados['esperado']),milhar(dados['alunos_perdidos'])]})
    c=ev.get('calibracao_coorte_reconstruida',{})
    d=ev.get('distribuicao_por_escola',{})
    calib=''
    if c.get('disponivel'):
        calib=(f'<p class="nota">Calibração aferida em 2023→2024 com frações de série tomadas apenas '
               f'de 2024, para não usar o próprio ano medido: erro absoluto médio de '
               f'<strong>{num(c["mae"])}</strong> ({num(c["mae_coorte_minima"])} nas coortes de ao menos '
               f'20 alunos), viés de <strong>{num(c["vies_medio"])}</strong> e correlação de '
               f'<strong>{num(c["correlacao_pearson"],2)}</strong> com a medida exata.</p>')
    dist=''
    if d:
        dist=tabela(['distribuição por escola em '+d['transicao'],'valor'],
            [['escolas consideradas',d['escolas']],
             ['1º quartil',pct(d['p25'])],['mediana',f'<strong>{pct(d["mediana"])}</strong>'],
             ['3º quartil',pct(d['p75'])],
             ['escolas com evasão ≥ 20%',d['escolas_acima_de_20pc']],
             ['escolas com ganho líquido de alunos',d['escolas_com_ganho_liquido']]],'estreita')
    return (f'<p>{ev["definicao"]}</p><div class="formula">{ev["formula"]}</div>'
            +tabela(['transição','evasão da rede','natureza','escolas','coorte esperada','alunos perdidos'],linhas)
            +calib+'<div class="duas">'+dist+f'<div class="grafico">{imagem("evasao_rede_e_escolas.png")}</div></div>')


def bloco_modelos(e6):
    if not e6:return '<p class="vazio">Execute 10_modelar_evasao.py para gerar esta seção.</p>'
    comp={c['alvo']:c for c in e6['comparacao_com_regra']}
    linhas=[]
    for alvo,rotulo in (('evasao_alta','quartil superior de evasão'),('evasao_20pc','evasão ≥ 20%')):
        c=comp.get(alvo)
        if not c:continue
        ref=e6['referencias_sem_modelo'][alvo]
        supera='sim' if c['ic95_delta_vs_sempre_positivo'][0]>0 else 'não'
        linhas.append({'classe':'' if supera=='sim' else 'alerta','celulas':[
            rotulo,c['modelo_escolhido_na_validacao'],num(c['f1_modelo']),
            num(ref['Sempre_com_evasao_alta']['f1']),
            f"{num(c['delta_f1_vs_sempre_positivo'])} <span class='ic'>IC95 [{num(c['ic95_delta_vs_sempre_positivo'][0])}; {num(c['ic95_delta_vs_sempre_positivo'][1])}]</span>",
            f'<strong>{supera}</strong>']})
    melhores=sorted((r for r in e6['resultados'] if r['alvo']=='evasao_alta'),
                    key=lambda r:-float(r['roc_auc']))[:5]
    tab_auc=tabela(['conjunto','algoritmo','F1','ROC-AUC','positivos previstos'],
        [[r['conjunto'],r['algoritmo'],num(r['f1']),num(r['roc_auc']),
          f"{r['positivos_previstos']}/{r['n']}"] for r in melhores],'estreita')
    rel=e6.get('relacao_abandono_evasao',{})
    aviso=''
    if rel:
        aviso=(f'<div class="aviso"><strong>Cuidado ao comparar com a regra do abandono.</strong> '
               f'{rel["observacao"]} Spearman entre abandono e evasão: '
               f'<strong>{num(rel["spearman_abandono_x_evasao"],3)}</strong>; entre abandono e a razão '
               f'coorte/matrícula: <strong>{num(rel["spearman_abandono_x_razao_coorte_matricula"],3)}</strong>.</div>')
    return (tabela(['alvo','modelo escolhido na validação','F1','F1 do chute trivial',
                    'diferença','supera o trivial?'],linhas)
            +aviso+'<h3>Cinco melhores por capacidade de ordenar escolas</h3>'+tab_auc
            +f'<div class="grafico">{imagem("etapa6_previsao_evasao.png")}</div>')


def bloco_nacional(e10):
    if not e10:return ('<p class="vazio">Execute 12_evasao_nacional.py e 13_treinar_nacional.py '
                       'para gerar esta seção.</p>')
    a=e10['amostra'];part=e10['particao']
    comp={c['algoritmo']:c for c in e10.get('comparacoes_com_intervalo',[])}
    linhas=[]
    trivial=e10['referencias']['Sempre_positivo']['f1']
    for r in sorted(e10['resultados'],key=lambda r:-float(r['roc_auc'])):
        c=comp.get(r['algoritmo'],{})
        ic=c.get('ic95_delta_f1_vs_trivial')
        supera=bool(ic) and ic[0]>0
        linhas.append({'classe':'' if supera else 'alerta','celulas':[
            r['algoritmo'],num(r['f1']),num(r['roc_auc']),
            f"{num(c.get('delta_f1_vs_trivial'))} <span class='ic'>IC95 [{num(ic[0])}; {num(ic[1])}]</span>" if ic else '—',
            f"<strong>{'sim' if supera else 'não'}</strong>"]})
    por_uf=tabela(['estado','escolas','F1','ROC-AUC'],
        [[u['uf'],u['escolas'],num(u['f1']),num(u['roc_auc']) if u['roc_auc'] else '—']
         for u in e10.get('por_estado_de_teste',[])],'estreita')
    return (f'<p>Treino em <strong>{len(part["treino"])} estados</strong>, validação em '
            f'{", ".join(part["validacao"])} e avaliação final em <strong>{", ".join(part["teste"])}</strong>, '
            f'que não participam de nenhuma escolha. São {a["treino"]:,} escolas de treino e '
            f'{a["teste"]:,} de teste, com {a["atributos"]} atributos.</p>'.replace(',','.')
            +f'<p class="nota">Alvo: {e10["alvo"]}. O chute trivial alcança F1 de '
             f'<strong>{num(trivial)}</strong>.</p>'
            +tabela(['algoritmo','F1','ROC-AUC','diferença para o chute trivial','supera?'],linhas)
            +'<h3>Desempenho por estado nunca visto</h3>'+por_uf
            +f'<div class="grafico">{imagem("etapa10_nacional.png")}</div>')


def bloco_abandono(e4):
    if not e4:return ''
    linhas=[]
    for r in sorted(e4['resultados'],key=lambda r:-float(r['f1']))[:6]:
        linhas.append([r['conjunto'],r['algoritmo'],num(r['f1']),num(r['roc_auc'])])
    trivial=e4['referencias_constantes']['Sempre_com_piora']['f1']
    return ('<p>Resultado das etapas 2 a 4, em que o alvo era o aumento do abandono dentro do ano '
            'letivo, não a evasão. Servem de contraste.</p>'
            +tabela(['conjunto','algoritmo','F1','ROC-AUC'],linhas,'estreita')
            +f'<div class="aviso">O chute trivial de marcar todas as escolas alcança F1 de '
             f'<strong>{num(trivial)}</strong>: nenhum dos modelos de abandono o supera.</div>'
            +f'<div class="grafico">{imagem("etapa4_comparacao_porte.png")}</div>')


def bloco_escolas(linhas_ev):
    atual=[r for r in linhas_ev if r['metodo']=='coorte_censo' and float(r['coorte_esperada'])>=20]
    if not atual:return ''
    atual.sort(key=lambda r:-float(r['taxa_evasao']))
    def tipo(nome):
        n=nome.upper()
        if 'EEEMTI' in n:return 'tempo integral'
        if 'TIRADENTES' in n or 'CTPM' in n:return 'militar'
        return 'regular'
    linhas=[[r['escola'][:44],r['municipio'],f"{float(r['coorte_esperada']):.0f}",
             f"<strong>{pct(r['taxa_evasao'])}</strong>",pct(float(r['abandono_em'])/100),
             f"<span class='tag {'alerta2' if tipo(r['escola'])!='regular' else ''}'>{tipo(r['escola'])}</span>"]
            for r in atual[:15]]
    grupos={}
    for r in atual:grupos.setdefault(tipo(r['escola']),[]).append(float(r['taxa_evasao']))
    import statistics
    resumo=tabela(['tipo de escola','escolas','evasão mediana'],
        [[k,len(v),pct(statistics.median(v))] for k,v in
         sorted(grupos.items(),key=lambda x:-statistics.median(x[1]))],'estreita')
    return ('<p>Escolas com maior evasão na transição medida. A coluna de abandono mostra que as '
            'duas medidas não andam juntas.</p>'
            +tabela(['escola','município','coorte','evasão','abandono','tipo'],linhas)
            +'<h3>Por tipo de escola</h3>'+resumo
            +'<div class="aviso"><strong>Leia com cuidado.</strong> Escolas de tempo integral e '
             'militares aparecem muito acima das regulares. São escolas seletivas, e o aluno que sai '
             'costuma voltar para a rede regular: isso é transferência, que o método conta como '
             'evasão. O número da rede inteira não sofre desse viés, porque transferências internas '
             'se cancelam; o ranking por escola sofre.</div>')


def bloco_validacao(ea):
    """Etapa A: a validação externa e a separação da migração para EJA."""
    if not ea:return ('<p class="vazio">Execute 16_validar_externo.py para gerar esta seção.</p>')
    v=ea['validacao_2021_2022_RO'];eja=ea['achado_eja'];ser=ea['achado_series']
    faixa=v['faixa_estimada_pelo_projeto']
    dentro=v['dentro_da_faixa']
    of=ea['taxas_oficiais_em']
    ro=next((d for d in of if 'Rond' in d['unidade']),None)
    tab_serie=''
    if ro:
        tab_serie=tabela(['indicador oficial (RO, ensino médio)','total','1ª série','2ª série','3ª série'],
            [[rot]+[f'{ro[chave][s]:.1f}%'.replace('.',',') if ro[chave].get(s) is not None else '—'
                    for s in ('total','1a','2a','3a')]
             for rot,chave in [('promoção','promocao'),('repetência','repetencia'),
                               ('evasão','evasao'),('migração para EJA','migracao_eja')]])
    cp=ser['coorte_do_projeto']
    tab_proj=tabela(['transição na coorte do projeto','evasão'],
        [['1ª → 2ª série',pct(cp['evasao_1a_para_2a'],2)],
         ['2ª → 3ª série',pct(cp['evasao_2a_para_3a'],2)]],'estreita')
    return (f'<p>O INEP publica taxa de evasão nos Indicadores de Fluxo Escolar, e separa quatro '
            f'destinos que somam 100%: promoção, repetência, evasão e <strong>migração para '
            f'EJA</strong>. O cálculo deste projeto não tem a categoria EJA, então conta como '
            f'evadido quem saiu do ensino médio regular para a educação de jovens e adultos.</p>'
            +f'<p class="{"destaque-ok" if dentro else "alerta-box"}">A faixa estimada pelo '
             f'projeto para Rondônia em 2021→2022 é de <strong>{num(faixa[0],1)}% a '
             f'{num(faixa[1],1)}%</strong>. O comparável oficial do INEP é de '
             f'<strong>{num(v["comparavel_oficial"],1)}%</strong>, que '
             f'<strong>{"cai dentro" if dentro else "fica fora"}</strong> da faixa. '
             f'É a primeira validação externa do projeto.</p>'
            +f'<p class="nota">O comparável soma evasão ({num(v["componente_evasao"],1)}%) e migração '
             f'para EJA ({num(v["componente_migracao_eja"],1)}%), ponderadas pela matrícula de 1ª e 2ª '
             f'série, porque a coorte do projeto exclui a 3ª série. Logo, o que o projeto mede é '
             f'<strong>saída do ensino médio regular</strong>, não evasão isolada: '
             f'<strong>{pct(eja["fatia_da_saida_que_e_eja_em_RO"])}</strong> dessa saída em '
             f'Rondônia é migração para EJA, de alunos que continuam estudando.</p>'
            +'<h3>Qual série concentra a perda</h3>'+tab_serie
            +f'<p class="nota">A <strong>2ª série é o gargalo</strong>, não a 1ª. A coorte do '
             f'projeto, decomposta para {cp["transicao"].replace("->","→")}, concorda com o padrão '
             f'oficial.</p>'
            +tab_proj
            +'<p class="nota">As taxas oficiais vão até 2021/2022 e não existem por escola, só '
             'por Brasil, região, UF e município. A transição 2023→2024, que é o número principal '
             'do projeto, não tem contraparte oficial publicada.</p>'
            +f'<div class="grafico">{imagem("etapa_a_validacao_externa.png")}</div>')


def bloco_trajetoria(e12,e11,e10):
    """Etapa 12: o melhor modelo do projeto, com cada métrica ao lado da referência."""
    if not e12:return ('<p class="vazio">Execute 19_trajetoria.py para gerar esta seção.</p>')
    prev=0.251
    if e10 and e10.get('resultados'):
        r0=e10['resultados'][0]
        prev=float(r0['positivos_reais'])/float(r0['n'])
    metas=e12['metas_do_roteiro']
    linhas=[]
    for r in sorted(e12['resultados'],key=lambda r:-float(r['roc_auc'])):
        g=e12.get('comparacao_com_etapa11',{}).get(r['algoritmo'],{})
        ganho=g.get('ganho')
        linhas.append({'classe':'','celulas':[
            r['algoritmo'],num(r['pr_auc']),num(r['roc_auc']),
            num(r['precisao_top50']),num(r['precisao_top200']),
            f"{num(ganho,4)}" if ganho is not None else '—']})
    tab=tabela(['algoritmo','PR-AUC','ROC-AUC','P@50','P@200','ganho sobre a Etapa 11'],linhas)
    tab_metas=tabela(['métrica','referência a superar','obtido','atinge a meta?'],
        [[k.replace('precisao_top','P@').replace('roc_auc','ROC-AUC').replace('pr_auc','PR-AUC'),
          num(v),num(metas['valores'][k]),
          f"<strong>{'sim' if metas['atingidas'][k] else 'não'}</strong>"]
         for k,v in metas['alvos'].items()])
    comp={c['algoritmo']:c for c in e12.get('comparacoes_com_intervalo',[])}
    melhor=max(e12['resultados'],key=lambda r:float(r['roc_auc']))
    c=comp.get(melhor['algoritmo'],{})
    ic=c.get('ic95_delta_f1_vs_trivial')
    bons=[x for x in comp.values() if x['ic95_delta_f1_vs_trivial'][0]>0]
    imp=e12.get('importancia_dos_atributos',[])
    tab_imp=tabela(['atributo de maior peso','peso','origem'],
        [[d['atributo'],num(d['peso'],5),d['origem']] for d in imp[:8]],'estreita') if imp else ''
    cal=e12.get('calibracao',{})
    return (f'<p>A base tem cinco anos por escola e as etapas anteriores liam apenas o ano-base. '
            f'Esta etapa acrescenta <strong>{e12["atributos"]["trajetoria"]} atributos de '
            f'trajetória</strong> aos {e12["atributos"]["base"]} de base: para cada indicador, a '
            f'variação do último ano, a tendência e a volatilidade entre 2021 e 2023. A janela '
            f'para em 2023 porque o alvo é a transição 2023→2024.</p>'
            +f'<p class="nota">A prevalência do alvo é de <strong>{pct(prev)}</strong>: uma lista '
             f'escolhida ao acaso acertaria essa fração. É a referência de toda a tabela abaixo.</p>'
            +tab
            +f'<p class="destaque-ok">Nas <strong>50 escolas de maior escore</strong>, '
             f'{pct(melhor["precisao_top50"])} estão de fato no quartil crítico, contra '
             f'{pct(prev)} de uma lista ao acaso — <strong>'
             f'{num(float(melhor["precisao_top50"])/prev,1)} vezes</strong> a taxa base. É o '
             f'número que importa para entregar uma lista de visita.</p>'
            +f'<p>Os <strong>{len(bons)} de {len(comp)} modelos</strong> superam o chute trivial '
             f'com intervalo de confiança acima de zero. A margem do '
             f'{melhor["algoritmo"]} é de {num(c.get("delta_f1_vs_trivial"))} '
             f'<span class="ic">IC95 [{num(ic[0])}; {num(ic[1])}]</span>.</p>' if ic else ''
            +'<h3>As metas do roteiro</h3>'+tab_metas
            +(f'<h3>O que de fato pesou</h3>{tab_imp}'
              f'<p class="nota">O que a trajetória mede é a escola <strong>encolhendo ou '
              f'crescendo</strong> (tendência e variação da matrícula) e <strong>o quanto ela '
              f'oscila</strong> (volatilidade da reprovação e da distorção).</p>' if imp else '')
            +(f'<p class="nota">A calibração isotônica foi testada no modelo vencedor e '
              f'<strong>não ajudou</strong>: ROC-AUC de {num(cal["metricas"]["roc_auc"])} contra '
              f'{num(melhor["roc_auc"])} sem calibração.</p>' if cal else '')
            +f'<div class="grafico">{imagem("etapa12_trajetoria.png")}</div>')


def bloco_periferia(ec):
    """Etapa C: o nível socioeconômico, e por que o gradiente aparente é falso."""
    if not ec:return ('<p class="vazio">Execute 17_inse_periferia.py para gerar esta seção.</p>')
    cob=ec['cobertura'];conf=ec['confundimento_por_estado']
    q=ec['evasao_por_quartil_inse'];area=ec['evasao_por_area']
    tab_q=tabela(['quartil de INSE','escolas','evasão agregada','mediana por escola'],
        [[f'Q{d["quartil"]}'+(' (menor INSE)' if d['quartil']==1 else
                              ' (maior INSE)' if d['quartil']==4 else ''),
          d['escolas'],pct(d['taxa_agregada'],2),pct(d['mediana'],2)] for d in q])
    tab_area=tabela(['área','escolas','evasão agregada','INSE médio'],
        [[d['area'],d['escolas'],pct(d['taxa_agregada'],2),num(d['inse_medio'],3)] for d in area],
        'estreita')
    sin=ec['sinal_para_o_modelo']
    tab_sin=tabela(['quartil de INSE','prevalência do alvo'],
        [[f'Q{d["quartil"]}',pct(d['prevalencia_alvo'])] for d in sin['por_quartil']],'estreita')
    return (f'<p>O INEP publica o <strong>Indicador de Nível Socioeconômico (INSE)</strong> por '
            f'escola, construído de itens sobre escolaridade dos pais, bens do domicílio e '
            f'infraestrutura da casa do aluno. A edição 2023 coincide com o ano-base do modelo e '
            f'cobre <strong>{pct(cob["proporcao"])}</strong> das escolas com evasão medida '
            f'({cob["casadas_com_inse"]:,} de {cob["escolas_com_evasao"]:,}).</p>'.replace(',','.')
            +tab_q
            +f'<p class="alerta-box">Lido de fora, isso diria que escola pobre evade duas vezes '
             f'mais. <strong>É falso.</strong> O gradiente é <strong>composição por estado</strong>: '
             f'o INSE é quase um rótulo de UF, e as UFs diferem enormemente em evasão por política '
             f'de rede. Dentro do mesmo estado a correlação média é de apenas '
             f'<strong>{num(conf["spearman_dentro_da_uf_media"])}</strong>, variando de '
             f'{num(conf["spearman_dentro_da_uf_minimo"])} a '
             f'{num(conf["spearman_dentro_da_uf_maximo"])}, e só '
             f'{conf["ufs_com_sinal_negativo"]} UFs têm o sinal esperado.</p>'
            +'<h3>Capital ou interior</h3>'+tab_area
            +'<p class="nota">O <strong>interior evade mais que a capital</strong>, com INSE '
             'praticamente igual — o contrário da intuição. E capital contra interior não é centro '
             'contra periferia dentro da cidade: delimitar periferia geográfica exigiria a '
             'coordenada da escola cruzada com setor censitário do IBGE.</p>'
            +'<h3>Serve para prever?</h3>'+tab_sin
            +f'<p class="nota">{sin["diagnostico"]}</p>'
            +f'<div class="grafico">{imagem("etapa_c_inse_periferia.png")}</div>')


def bloco_municipal(e13):
    """Etapa 13: quanto da evasão era transferência entre escolas da mesma cidade."""
    if not e13:return ('<p class="vazio">Execute 18_evasao_municipal.py para gerar esta seção.</p>')
    c=e13['cancelamento_intramunicipal'];a=e13['amostra']
    tab=tabela(['perda de alunos','total','leitura'],
        [['somando só escolas que perderam',milhar(c['perda_bruta_escolas']),
          'o que o nível da escola chama de evasão'],
         ['somando só municípios que perderam',milhar(c['perda_liquida_municipios']),
          'o que sobra depois do cancelamento'],
         ['<strong>cancelado pela agregação</strong>',f'<strong>{milhar(c["cancelado"])}</strong>',
          f'<strong>{pct(c["proporcao_cancelada"])} era transferência interna</strong>']])
    melhor=max(e13['resultados'],key=lambda r:float(r['roc_auc']))
    return (f'<p>Somar a coorte esperada e a observada de todas as escolas do município antes de '
            f'dividir faz a transferência interna se cancelar: a escola que perdeu tem observado '
            f'abaixo do esperado, a que recebeu tem acima, e na soma os dois se anulam.</p>'
            +tab
            +f'<p class="destaque-ok">Quase um terço do que o nível da escola chama de evasão é '
             f'<strong>transferência dentro da própria cidade</strong>. A taxa nacional não muda '
             f'({pct(c["taxa_nacional"],2)}), porque as somas são as mesmas; o que muda é o '
             f'<strong>rótulo de cada unidade</strong>, e é o rótulo que o modelo aprende.</p>'
            +f'<p class="nota">Com {a["municipios"]:,} municípios no lugar de 18.472 escolas, o '
             f'melhor ROC-AUC foi de {num(melhor["roc_auc"])}, abaixo do obtido no nível da '
             f'escola: limpar o rótulo melhorou a <strong>medição</strong>, não a previsão. '
             f'A pergunta também muda, de "qual escola visitar" para "qual rede municipal '
             f'priorizar".</p>'.replace(',','.')
            +f'<div class="grafico">{imagem("etapa13_municipal.png")}</div>')


def bloco_mecanismo(ed):
    """Etapa D: o mecanismo da 2ª série nos 27 estados. Mecanismo, não motivo."""
    if not ed:return ('<p class="vazio">Execute 20_mecanismo_series.py para gerar esta seção.</p>')
    m=ed['medias_por_destino_e_serie'];c=ed['contagens'];dist=ed['distorcao_idade_serie']
    rot={'promocao':'promoção','repetencia':'repetência','evasao':'evasão',
         'migracao_eja':'migração para EJA'}
    tab=tabela(['destino','1ª série','2ª série','3ª série'],
        [[rot[d],pct(m[d]['1a']/100),pct(m[d]['2a']/100),pct(m[d]['3a']/100)]
         for d in ('promocao','repetencia','evasao','migracao_eja')])
    ufs=sorted(ed['por_uf'],key=lambda d:-(d['saida_2a'] or 0))
    extremos=tabela(['UF','região','saída 1ª','saída 2ª','saída 3ª','a troca aparece?'],
        [[d['uf'],d['regiao'],pct((d['saida_1a'] or 0)/100),pct((d['saida_2a'] or 0)/100),
          pct((d['saida_3a'] or 0)/100),
          f"<strong>{'sim' if d['troca_retencao_por_saida'] else 'não'}</strong>"]
         for d in ufs[:3]+ufs[-3:]],'estreita')
    reg=tabela(['região','UFs','saída 1ª','saída 2ª','saída 3ª','com a troca'],
        [[d['regiao'],d['ufs'],pct(d['saida_1a']/100),pct(d['saida_2a']/100),
          pct(d['saida_3a']/100),f"{d['ufs_com_troca']} de {d['ufs']}"]
         for d in ed['por_regiao']],'estreita')
    return ('<p class="alerta-box"><strong>Esta seção mostra mecanismo, não motivo.</strong> '
            'Para onde os alunos vão, os dados respondem, porque os quatro destinos do INEP somam '
            '100% e são contabilidade fechada. <strong>Por que</strong> o aluno saiu não está em '
            'nenhum arquivo do INEP: o Censo não tem campo de motivo de saída e os microdados '
            'individuais foram suprimidos em 2022.</p>'
            +f'<p>Médias das 27 unidades da federação, rede pública, transição 2021/2022:</p>'
            +tab
            +'<p class="destaque-ok">A <strong>2ª série reprova MENOS que a 1ª</strong> e ainda '
             'assim perde muito mais aluno. Na 1ª série a escola segura o aluno em dificuldade '
             'reprovando-o; na 2ª a reprovação cai e a saída salta. Como os destinos somam 100%, '
             'é uma <strong>troca aritmética de retenção por saída</strong>, não coincidência de '
             'dois indicadores.</p>'
            +tabela(['o padrão aparece em quantos estados','contagem'],
                [['a 2ª série é a de maior saída',
                  f"<strong>{c['ufs_em_que_a_2a_tem_maior_saida']} de {c['total_de_ufs']}</strong>"],
                 ['a 2ª reprova menos E perde mais que a 1ª',
                  f"<strong>{c['ufs_com_a_troca_retencao_por_saida']} de {c['total_de_ufs']}</strong>"],
                 ['a coorte do projeto também aponta a 2ª (2023→2024)',
                  c['ufs_em_que_a_coorte_do_projeto_concorda']]],'estreita')
            +'<h3>Os extremos e as regiões</h3>'+extremos+reg
            +'<h3>Duas explicações candidatas, descartadas</h3>'
            +f'<p>A <strong>distorção idade-série não explica</strong>: dentro de cada UF, entre '
             f'escolas, a correlação média é de <strong>'
             f'{num(dist["media_2a_dentro_da_uf"])}</strong> e o sinal se divide quase meio a meio '
             f'entre os estados. A <strong>migração para EJA não é história da 2ª série</strong>: '
             f'responde por {num(ed["fatia_eja_na_saida"]["1a_serie"],1)}% da saída da 1ª e '
             f'{num(ed["fatia_eja_na_saida"]["2a_serie"],1)}% da 2ª — fatia igual, e a 2ª perde '
             f'mais no total, não mais para a EJA.</p>'
            +f'<p class="nota">{dist["ressalva"]}. E as duas medidas de série não têm o mesmo '
             f'denominador: a oficial mede a perda entre quem estava na série, a do projeto entre '
             f'quem deveria chegar à seguinte — por isso a concordância por UF é fraca mesmo com '
             f'o agregado nacional concordando.</p>'
            +f'<div class="grafico">{imagem("etapa_d_mecanismo_series.png")}</div>')


def bloco_curvas(ee):
    """Etapa E: de onde vem o teto — volume, diversidade geográfica ou atributos."""
    if not ee:return ('<p class="vazio">Execute 21_curva_ablacao.py para gerar esta seção.</p>')
    g=ee['ganhos'];conj=ee['conjuntos']
    alg=max((d for d in ee['curva_por_volume'] if d['fracao']==1.0),
            key=lambda d:d['roc_auc_medio'])['algoritmo']
    vol=[d for d in ee['curva_por_volume'] if d['algoritmo']==alg]
    uf=[d for d in ee['curva_por_diversidade'] if d['algoritmo']==alg]
    t_vol=tabela(['escolas no treino','ROC-AUC','desvio','P@50'],
        [[milhar(d['escolas']),num(d['roc_auc_medio']),num(d.get('roc_auc_desvio')),
          num(d['p50_medio'])] for d in vol],'estreita')
    t_uf=tabela(['estados no treino','escolas médias','ROC-AUC','desvio'],
        [[d['estados'],milhar(d['escolas_medias']),num(d['roc_auc_medio']),
          num(d.get('roc_auc_desvio'))] for d in uf],'estreita')
    algos=sorted({a['algoritmo'] for a in ee['ablacao']})
    t_abl=tabela(['conjunto de atributos','nº']+algos,
        [[c['nome'],c['atributos']]
         +[num(next((a['roc_auc'] for a in ee['ablacao']
                     if a['conjunto']==c['nome'] and a['algoritmo']==al),None))
           for al in algos] for c in conj])
    t_g=tabela(['fonte de ganho','ganho em ROC-AUC'],
        [['volume de escolas (total)',num(g['volume_total'])],
         ['volume, só o trecho final',num(g['volume_trecho_final'])],
         ['diversidade geográfica',num(g['diversidade_geografica'])],
         ['conjunto de atributos',num(g['conjunto_de_atributos'])]],'estreita')
    return (f'<p>Esta seção não mede desempenho, mede <strong>de onde vem o limite</strong>. '
            f'Três hipóteses que até aqui estavam misturadas: falta volume, falta diversidade '
            f'de redes de ensino, ou falta sinal nos atributos. Os hiperparâmetros são fixos nos '
            f'três experimentos, escolhidos uma vez, para isolar o efeito do dado.</p>'
            +f'<h3>Curva por volume de dados ({alg})</h3>'+t_vol
            +f'<h3>Curva por diversidade geográfica ({alg})</h3>'+t_uf
            +'<p class="nota">A primeira curva sorteia escolas dentro dos mesmos 20 estados de '
             'desenvolvimento, então mede volume. A segunda sorteia estados, então mede variedade '
             'de redes — que é o que o desenho de validação entre estados exige.</p>'
            +'<h3>Ablação de atributos</h3>'+t_abl
            +'<p class="nota">Conjuntos cumulativos, ROC-AUC nos sete estados reservados.</p>'
            +'<h3>Comparando as fontes de ganho</h3>'+t_g
            +f'<p class="{"destaque-ok" if ee["satura"] else "alerta-box"}">'
             f'<strong>Veredito:</strong> {ee["veredito"]}.</p>'
            +f'<div class="grafico">{imagem("etapa_e_curva_ablacao.png")}</div>')


# Regras só para a impressão: a tela usa largura fluida, o papel precisa de
# margens, de não cortar tabela no meio e de não estourar as imagens.
CSS_IMPRESSAO="""
@page { size: A4; margin: 14mm 12mm; }
body { background: #fff !important; font-size: 9.5pt; }
main, .cartoes { max-width: none !important; }
h1 { font-size: 20pt; }
h2 { font-size: 13pt; break-after: avoid; }
h3 { font-size: 11pt; break-after: avoid; }
table { break-inside: avoid; font-size: 8.5pt; width: 100%; }
tr, thead { break-inside: avoid; }
img { max-width: 100% !important; height: auto !important; break-inside: avoid; }
.grafico, .cartao { break-inside: avoid; }
p, li { orphans: 3; widows: 3; }
"""


def gerar_pdf(p):
    """Grava o PDF ao lado do HTML, se o WeasyPrint estiver disponível.

    É importação opcional de propósito: o WeasyPrint não entra no
    requirements.txt para não obrigar quem só quer rodar as análises a
    instalar as bibliotecas de renderização. Quem quiser o PDF instala com
    'pip install weasyprint' e roda o relatório de novo.
    """
    try:
        from weasyprint import HTML as _HTML, CSS as _CSS
    except ImportError:
        p.info('PDF não gerado: o WeasyPrint não está instalado. Para gerar, use '
               '"pip install weasyprint" e rode este script de novo')
        return None
    try:
        destino=SAIDA.with_suffix('.pdf')
        _HTML(filename=str(SAIDA)).write_pdf(str(destino),
                                             stylesheets=[_CSS(string=CSS_IMPRESSAO)])
        p.ok(f'{destino.name} ({destino.stat().st_size/1024:.0f} KB)')
        return destino
    except Exception as erro:
        p.aviso(f'PDF não gerado: {erro}')
        return None


def main():
    p=Painel('ETAPA 8 — RELATÓRIO VISUAL',total_etapas=2)
    p.etapa_nova('Lendo resultados')
    ev=ler_json('evasao_resumo.json');e6=ler_json('etapa6_resumo.json');e4=ler_json('etapa4_resumo.json')
    e10=ler_json('etapa10_nacional.json')
    ea=ler_json('etapa_a_validacao_externa.json');e11=ler_json('etapa11_ampliado.json')
    e12=ler_json('etapa12_trajetoria.json');ec=ler_json('etapa_c_inse.json')
    e13=ler_json('etapa13_municipal.json');ed=ler_json('etapa_d_mecanismo.json')
    ee=ler_json('etapa_e_curva_ablacao.json')
    linhas_ev=ler_csv(DADOS/'evasao_escolas.csv')
    for nome,obj in (('evasao_resumo.json',ev),('etapa6_resumo.json',e6),
                     ('etapa4_resumo.json',e4),('etapa10_nacional.json',e10),
                     ('etapa_a_validacao_externa.json',ea),('etapa11_ampliado.json',e11),
                     ('etapa12_trajetoria.json',e12),('etapa_c_inse.json',ec),
                     ('etapa13_municipal.json',e13)):
        (p.ok if obj else p.aviso)(f'{nome}: {"lido" if obj else "ausente, seção será omitida"}')
    p.fim_etapa()

    p.etapa_nova('Montando o relatório')
    medida=None
    if ev:
        for k,d in ev['transicoes_calculadas'].items():
            if d.get('metodo')=='coorte_censo':medida=(k,d)
    cartoes=''
    if medida:
        k,d=medida
        cartoes+=(f'<div class="cartao"><span class="rotulo">evasão medida {k.replace("->","→")}</span>'
                  f'<span class="valor">{pct(d["taxa_evasao"])}</span>'
                  f'<span class="pe">{milhar(d["alunos_perdidos"])} alunos de '
                  f'{milhar(d["esperado"])}</span></div>')
    if e6:
        c=next((x for x in e6['comparacao_com_regra'] if x['alvo']=='evasao_alta'),None)
        if c:
            supera=c['ic95_delta_vs_sempre_positivo'][0]>0
            cartoes+=(f'<div class="cartao"><span class="rotulo">melhor modelo (F1)</span>'
                      f'<span class="valor">{num(c["f1_modelo"],3)}</span>'
                      f'<span class="pe">chute trivial: {num(c["f1_sempre_positivo"],3)} — '
                      f'{"supera" if supera else "não supera"}</span></div>')
    if ev:
        d=ev.get('distribuicao_por_escola',{})
        if d:
            cartoes+=(f'<div class="cartao"><span class="rotulo">escolas com evasão ≥ 20%</span>'
                      f'<span class="valor">{d["escolas_acima_de_20pc"]}</span>'
                      f'<span class="pe">de {d["escolas"]} escolas avaliadas</span></div>')
    # O cartão principal é o melhor modelo disponível: a Etapa 12 se existir, a 10 senão.
    final=e12 or e10
    if final:
        comp=final.get('comparacoes_com_intervalo',[])
        bons=[c for c in comp if c['ic95_delta_f1_vs_trivial'][0]>0]
        melhor=max(final['resultados'],key=lambda r:float(r['roc_auc']))
        prev=0.251
        if e10 and e10.get('resultados'):
            r0=e10['resultados'][0];prev=float(r0['positivos_reais'])/float(r0['n'])
        if melhor.get('precisao_top50') is not None:
            cartoes+=(f'<div class="cartao"><span class="rotulo">acerto nas 50 primeiras '
                      f'(P@50)</span>'
                      f'<span class="valor">{pct(melhor["precisao_top50"])}</span>'
                      f'<span class="pe">contra {pct(prev)} de uma lista ao acaso · '
                      f'{melhor["algoritmo"]}</span></div>')
        cartoes+=(f'<div class="cartao"><span class="rotulo">ordenação · ROC-AUC</span>'
                  f'<span class="valor">{num(melhor["roc_auc"],3)}</span>'
                  f'<span class="pe">{melhor["algoritmo"]} em 7 estados nunca vistos · '
                  f'{len(bons)} de {len(comp)} superam o trivial</span></div>')
    if ea:
        v=ea['validacao_2021_2022_RO']
        cartoes+=(f'<div class="cartao"><span class="rotulo">validação externa contra o INEP'
                  f'</span>'
                  f'<span class="valor">{"passa" if v["dentro_da_faixa"] else "falha"}</span>'
                  f'<span class="pe">oficial {num(v["comparavel_oficial"],1)}% dentro da faixa '
                  f'{num(v["faixa_estimada_pelo_projeto"][0],1)}–'
                  f'{num(v["faixa_estimada_pelo_projeto"][1],1)}% do projeto</span></div>')
        cartoes+=(f'<div class="cartao"><span class="rotulo">da saída medida, quanto é EJA</span>'
                  f'<span class="valor">'
                  f'{pct(ea["achado_eja"]["fatia_da_saida_que_e_eja_em_RO"])}</span>'
                  f'<span class="pe">em Rondônia: alunos que seguem estudando, não evadidos'
                  f'</span></div>')
    if e13:
        c=e13['cancelamento_intramunicipal']
        cartoes+=(f'<div class="cartao"><span class="rotulo">era transferência na mesma cidade'
                  f'</span>'
                  f'<span class="valor">{pct(c["proporcao_cancelada"])}</span>'
                  f'<span class="pe">{milhar(c["cancelado"])} de '
                  f'{milhar(c["perda_bruta_escolas"])} alunos "perdidos"</span></div>')
    limitacoes=((ev.get('limitacoes',[]) if ev else [])+(e6.get('cuidados',[]) if e6 else [])
                +(e10.get('cuidados',[]) if e10 else [])
                +(ea.get('limitacoes',[]) if ea else [])
                +(ec.get('limitacoes',[]) if ec else [])
                +(e13.get('limitacoes',[]) if e13 else [])
                +(ed.get('limitacoes',[]) if ed else [])
                +(ee.get('limitacoes',[]) if ee else [])
                +(e12.get('limitacoes',[]) if e12 else []))
    vistas=set();unicas=[]
    for x in limitacoes:
        if x not in vistas:vistas.add(x);unicas.append(x)
    html=TEMPLATE.format(
        data=date.today().strftime('%d/%m/%Y'),
        cartoes=cartoes,
        validacao=bloco_validacao(ea),
        evasao=bloco_evasao(ev),
        escolas=bloco_escolas(linhas_ev),
        trajetoria=bloco_trajetoria(e12,e11,e10),
        periferia=bloco_periferia(ec),
        municipal=bloco_municipal(e13),
        mecanismo=bloco_mecanismo(ed),
        curvas=bloco_curvas(ee),
        modelos=bloco_modelos(e6),
        nacional=bloco_nacional(e10),
        abandono=bloco_abandono(e4),
        limitacoes=''.join(f'<li>{x}</li>' for x in unicas))
    SAIDA.write_text(html,encoding='utf-8')
    p.ok(f'{SAIDA.name} ({SAIDA.stat().st_size/1024:.0f} KB)')
    gerar_pdf(p)
    p.destaque(f'abra: {SAIDA}')
    p.fim_etapa()
    p.encerrar()


TEMPLATE="""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Previsão de evasão no ensino médio com aprendizado de máquina</title>
<style>
:root{{--fundo:#fbfaf8;--papel:#fff;--texto:#1c1b19;--suave:#5f5c57;--linha:#e6e2dc;
--azul:#1f5f8b;--vermelho:#b03a2e;--amarelo:#fff8e6;--amarelo-b:#e0b64a;--verde:#1e7a4d;}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--fundo:#16151a;--papel:#1e1d23;
--texto:#ece9e4;--suave:#a5a19a;--linha:#33313a;--azul:#6fb3dd;--vermelho:#e8796a;
--amarelo:#2e2718;--amarelo-b:#8a6d28;--verde:#5fc08c;}}}}
:root[data-theme="dark"]{{--fundo:#16151a;--papel:#1e1d23;--texto:#ece9e4;--suave:#a5a19a;
--linha:#33313a;--azul:#6fb3dd;--vermelho:#e8796a;--amarelo:#2e2718;--amarelo-b:#8a6d28;--verde:#5fc08c;}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--fundo);color:var(--texto);
font:16px/1.65 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;}}
.capa{{padding:48px 16px 28px;border-bottom:1px solid var(--linha);background:var(--papel)}}
.dentro{{max-width:960px;margin:0 auto;padding:0 16px}}
h1{{margin:0 0 6px;font-size:1.75rem;letter-spacing:-.02em}}
.sub{{color:var(--suave);margin:0}}
.cartoes{{display:flex;flex-wrap:wrap;gap:14px;margin:26px 0 0}}
.cartao{{flex:1 1 200px;background:var(--fundo);border:1px solid var(--linha);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:3px}}
.rotulo{{font-size:.76rem;text-transform:uppercase;letter-spacing:.06em;color:var(--suave)}}
.valor{{font-size:1.9rem;font-weight:650;line-height:1.1}}
.pe{{font-size:.82rem;color:var(--suave)}}
section{{margin:40px 0}}
h2{{font-size:1.2rem;border-left:3px solid var(--azul);padding-left:10px;margin:0 0 14px}}
h3{{font-size:.98rem;color:var(--suave);margin:22px 0 8px;font-weight:600}}
table{{width:100%;border-collapse:collapse;margin:12px 0;font-size:.9rem;background:var(--papel);
border:1px solid var(--linha);border-radius:8px;overflow:hidden}}
th{{text-align:left;background:var(--fundo);font-size:.78rem;text-transform:uppercase;
letter-spacing:.05em;color:var(--suave);padding:9px 11px;border-bottom:1px solid var(--linha)}}
td{{padding:9px 11px;border-bottom:1px solid var(--linha)}}
tr:last-child td{{border-bottom:none}}
tr.destaque td{{background:color-mix(in srgb,var(--azul) 8%,transparent)}}
tr.alerta td{{background:var(--amarelo)}}
table.estreita{{font-size:.85rem}}
.formula{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.84rem;background:var(--papel);
border:1px solid var(--linha);border-left:3px solid var(--azul);border-radius:6px;padding:11px 13px;
margin:12px 0;overflow-x:auto;white-space:pre}}
.aviso{{background:var(--amarelo);border:1px solid var(--amarelo-b);border-radius:8px;
padding:12px 14px;margin:16px 0;font-size:.9rem}}
.nota{{font-size:.88rem;color:var(--suave)}}
.destaque-ok{{background:#eef7f1;border-left:4px solid var(--verde);padding:.8rem 1rem;
  border-radius:4px}}
.alerta-box{{background:var(--amarelo);border-left:4px solid var(--amarelo-b);padding:.8rem 1rem;
  border-radius:4px}}
.grafico img{{width:100%;height:auto;border:1px solid var(--linha);border-radius:8px;background:#fff}}
.duas{{display:grid;grid-template-columns:1fr;gap:16px}}
@media(min-width:760px){{.duas{{grid-template-columns:minmax(260px,.8fr) 1.2fr;align-items:start}}}}
.tag{{display:inline-block;font-size:.72rem;padding:2px 8px;border-radius:99px;
background:var(--fundo);border:1px solid var(--linha);color:var(--suave)}}
.tag.medida{{border-color:var(--verde);color:var(--verde)}}
.tag.estimada{{border-color:var(--amarelo-b)}}
.tag.alerta2{{border-color:var(--vermelho);color:var(--vermelho)}}
.ic{{color:var(--suave);font-size:.8rem}}
ul.lim li{{margin:5px 0;font-size:.89rem}}
.vazio{{color:var(--suave);font-style:italic}}
footer{{border-top:1px solid var(--linha);margin-top:44px;padding:20px 0 48px;
color:var(--suave);font-size:.84rem}}
</style></head><body>
<div class="capa"><div class="dentro">
<h1>Previsão de evasão no ensino médio com aprendizado de máquina</h1>
<p class="sub">Validação entre estados, curvas de aprendizado e o teto dos indicadores públicos do INEP · 18.472 escolas, 27 UFs · gerado em {data}</p>
<div class="cartoes">{cartoes}</div>
</div></div>
<main class="dentro">
<section><h2>1 · O alvo: como a evasão é medida e validada</h2>{validacao}</section>
<section><h2>2 · Os dados: evasão por escola, município e rede</h2>{evasao}</section>
<section><h2>3 · O modelo: seis algoritmos, 56 atributos, validação entre estados</h2>{trajetoria}</section>
<section><h2>4 · De onde vem o teto: curvas de aprendizado e ablação</h2>{curvas}</section>
<section><h2>5 · Diagnóstico I — ruído de rótulo: transferência entre escolas</h2>{municipal}</section>
<section><h2>6 · Diagnóstico II — confundimento: o nível socioeconômico</h2>{periferia}</section>
<section><h2>7 · Diagnóstico III — estrutura de subgrupo: qual série perde alunos</h2>{mecanismo}</section>
<section><h2>8 · Aplicação: a lista de escolas para visita</h2>{escolas}</section>
<section><h2>Anexo A · Resultado anterior com a base nacional (Etapa 10)</h2>{nacional}</section>
<section><h2>Anexo B · Previsão só com Rondônia</h2>{modelos}</section>
<section><h2>Anexo C · Modelos de abandono (etapas iniciais)</h2>{abandono}</section>
<section><h2>Limitações</h2><ul class="lim">{limitacoes}</ul></section>
</main>
<footer class="dentro">
Fontes: INEP — Taxas de Rendimento Escolar por Escola (2021–2025), Taxas de Distorção Idade-Série
por Escola (2021–2024) e Microdados do Censo Escolar da Educação Básica (2021–2024).
Relatório gerado por <code>14_relatorio.py</code>.
</footer></body></html>"""

if __name__=='__main__':main()
