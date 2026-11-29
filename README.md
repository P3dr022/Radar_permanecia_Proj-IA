# Radar de Permanência Escolar — distorção idade-série, porte escolar e evasão

**Projeto idealizado pelos dicentes Thelio de Sousa, Walace Cardoso, Pedro Sampaio.**

**Perguntas de pesquisa:**

1. Dados públicos do INEP ajudam a identificar escolas estaduais de Ensino Médio de Rondônia com aumento de **pelo menos 3 pontos percentuais** na taxa de abandono no ano seguinte? (Etapas 2 a 4) — **Resposta: não.**
2. Qual é a **taxa de evasão escolar** dessas escolas, medida entre anos letivos? (Etapa 5) — **Resposta: sim, e validada contra o INEP na Etapa A.**
3. Esses mesmos indicadores conseguem **prever** quais escolas terão mais evasão? (Etapas 6, 10, 11 e 12) — **Resposta: parcialmente, com sinal fraco de ordenação.**
4. Dada uma lista de N escolas que a equipe consegue visitar, o modelo escolhe melhor essas N do que a regra do abandono ou do que o acaso? (Etapa 12) — **Resposta: sim, com folga.** Nas 50 primeiras escolas o acerto é de **78%** contra uma prevalência de 25,1%.

A pergunta 4 não é um resultado novo: é a pergunta 3 medida pela régua do uso real, que é entregar uma lista de prioridade de visita, e não rotular escolas uma a uma.

**Sobre o que a "evasão" deste projeto mede.** A Etapa A descobriu que o INEP separa quatro destinos que somam 100% — promoção, repetência, evasão e **migração para EJA** — e que o cálculo deste projeto não tem a categoria EJA. Em Rondônia, **25,3%** do que o projeto chama de evasão é migração para a educação de jovens e adultos, de alunos que continuam estudando. A grandeza medida aqui é, portanto, **saída do ensino médio regular**, e é assim que deve ser citada. Corrigir por escola não é possível, porque o INEP publica a taxa de EJA apenas agregada por UF.

**Dados utilizados:** Taxas de Rendimento Escolar por Escola (2021–2025), Taxas de Distorção Idade-Série por Escola (2021–2024), Microdados do Censo Escolar da Educação Básica (2021–2024), **Taxas de Transição Escolar entre Anos Letivos (2021/2022)** e **Indicador de Nível Socioeconômico por escola (INSE 2023)**, todos do INEP.

## Resultado principal

Base comum às duas etapas: 812 exemplos escola-ano de 2021→2022 a 2024→2025. Treinamento: 394; validação: 203; avaliação de 2025: 215 escolas, das quais 37 tiveram aumento de abandono >= 3 p.p.

### Etapa 3 — distorção idade-série

- Distorção total do Ensino Médio presente em **812/812** exemplos; distorção da 1ª série em **793/812** (19 ausentes tratados com imputação ajustada somente no treino).
- O KNN com as duas variáveis adicionais de distorção teve F1 **0,2632** (original: **0,1667**), recall **0,2703** (original: **0,1351**) e ROC-AUC **0,6090** (original: **0,5304**).
- Apesar da melhora, o modelo **não é confiável para alertas reais**: acerta 10 das 37 pioras, com 29 alarmes falsos. A referência trivial “sempre prever piora” tem F1 de 0,2937.
- Intervalo bootstrap exploratório de 95% para diferença de F1 do KNN: **[-0,0066; 0,2036]**. Inclui zero; não é evidência conclusiva de melhora.
- Nas 20 escolas com maiores escores do KNN ampliado, 7 tiveram piora (35%); na amostra total, foram 37/215 (17,2%). Isso é exploratório, não recomendação de política pública.

### Etapa 4 — porte escolar (matrículas)

- Matrículas de Ensino Médio (`QT_MAT_MED`) e totais da educação básica (`QT_MAT_BAS`) integradas por código INEP e ano, com cobertura integral: **819/819** observações escola-ano, sem ausentes. O MD5 oficial de cada pacote do Censo é conferido na extração.
- **O porte não melhorou a previsão.** Em relação ao conjunto com distorção, a Árvore subiu 0,0525 em F1 e o Naive Bayes 0,0517, mas o KNN, melhor modelo da Etapa 3, **caiu** 0,0385 em F1, 0,036 em ROC-AUC e 0,15 na precisão do top-20.
- Todos os intervalos bootstrap de 95% para a diferença de F1 incluem zero: Árvore **[-0,0258; 0,1503]**, KNN **[-0,1557; 0,0887]**, Naive Bayes **[-0,0271; 0,1389]**.
- O maior F1 observado, **0,2927** do Naive Bayes ampliado, continua **abaixo da referência trivial** (0,2937) e vem com ROC-AUC de **0,5011**, ou seja, ordenação equivalente ao acaso. O ganho de F1 decorre de o modelo classificar mais escolas como positivas (45 predições, 12 acertos, 33 alarmes falsos), não de maior capacidade de discriminação.
- **Achado descritivo relevante:** escolas pequenas de fato oscilam mais. No 1º quartil de matrículas de Ensino Médio (1 a 105 alunos) a oscilação média absoluta do abandono é de **5,98 p.p.**, contra 3,78 a 4,30 p.p. nos demais quartis. Mas a correlação de Spearman entre porte e oscilação é de apenas **+0,108**, e a taxa de piora **cresce** com o porte (0,181 no 1º quartil contra 0,232 no 4º). O efeito é fraco e não monotônico, o que explica a ausência de ganho preditivo.

### Etapa 5 — evasão escolar

**Abandono e evasão não são a mesma coisa.** O abandono publicado pelo INEP, usado nas etapas anteriores, mede quem deixa de frequentar **durante** o ano letivo e continua contado na matrícula daquele ano. A evasão calculada aqui é **inter-anual**: entre os alunos que terminaram o ano letivo como aprovados ou reprovados e deveriam seguir matriculados no ano seguinte, a proporção que não aparece na matrícula.

O cálculo é por coorte, restrito às séries 2 e 3 do ano seguinte, porque só nelas o fluxo é fechado: ingressantes novos entram na 1ª série e contaminariam a conta.

```
esperado(t+1)  = m1(t)·a1(t) + m2(t)·(r2(t)+a2(t)) + m3(t)·r3(t)
observado(t+1) = m2(t+1) + m3(t+1)
evasão         = (esperado − observado) / esperado
```

| Transição | Evasão da rede estadual | Natureza |
|---|---:|---|
| 2021→2022 | 16,5% a 18,6% | estimada |
| 2022→2023 | 12,4% a 14,1% | estimada |
| **2023→2024** | **7,9%** | **medida** |

- A matrícula por série só existe no Censo **a partir de 2023**, então apenas 2023→2024 é medida diretamente; nas anteriores a matrícula por série é reconstruída por frações e o resultado é apresentado como **faixa**, não como valor pontual.
- A queda de ~17% para ~8% é compatível com a recuperação do fluxo escolar após o período de pandemia, mas as duas primeiras transições são estimativas e não sustentam leitura fina de tendência.
- Em 2023→2024, dos 42.324 alunos que deveriam seguir matriculados, **3.346 não apareceram**.
- Distribuição por escola em 2023→2024 (169 escolas com coorte de ao menos 20 alunos): mediana **9,2%**, p25 3,0%, p75 16,0%. **24 escolas** tiveram evasão igual ou superior a 20% e **37** terminaram com mais alunos do que o esperado, o que em geral indica recebimento de transferências.
- **Calibração** da reconstrução, aferida em 2023→2024 com frações de série tomadas apenas de 2024, para não usar o próprio ano medido: erro absoluto médio de **0,069** (**0,051** nas coortes de ao menos 20 alunos), viés praticamente nulo (**+0,001**) e correlação de **0,79** com a medida exata.
- Escolas que **encerram a oferta** de Ensino Médio ficam fora da conta: a saída dos alunos é transferência, não evasão. Foram 2 escolas em 2021→2022, 1 em 2022→2023 e 2 em 2023→2024.
- A transição **2024→2025 não é calculável**: o Censo Escolar de 2025 ainda não foi publicado.
- O cálculo é verificado por `09_validar_evasao.py`, que recalcula a evasão de 2023→2024 por um caminho independente e confere as identidades dos dados do INEP. São 7 testes e todos passam.

### Etapa 6 — prever a evasão

As etapas 2 a 4 preveem aumento do **abandono**. A Etapa 6 troca o alvo pela **evasão** calculada na Etapa 5, que é o fenômeno de interesse, e usa uma divisão temporal nova: treino em 2021→2022, validação em 2022→2023 e teste em **2023→2024**, a única safra em que a evasão é medida com a matrícula por série do Censo. O ruído da reconstrução fica no alvo de treino, não no de avaliação.

Dois alvos foram testados. O principal é **estar no quartil de maior evasão do próprio ano**, que mantém a prevalência fixa em 25% nas três safras e neutraliza a queda da evasão ao longo do período. O secundário é evasão de pelo menos 20%, cuja prevalência cai de 47% para 14% entre a primeira e a última safra.

| Referência / modelo | F1 (quartil superior) | ROC-AUC |
|---|---:|---:|
| Regra do abandono (quartil superior de abandono) | 0,093 | 0,392 |
| Chute trivial (marcar todas as escolas) | 0,406 | — |
| Modelo escolhido na validação (KNN, com TDI e porte) | 0,424 | 0,583 |
| Melhor do teste (Naive Bayes, com TDI e porte) | 0,460 | 0,595 |

- **Contra a regra do abandono o ganho é grande e significativo:** +0,331 de F1, intervalo bootstrap de 95% em [0,184; 0,460], que não inclui zero. É o primeiro resultado estatisticamente consistente do projeto.
- **Contra o chute trivial, não há ganho:** +0,018 de F1, com intervalo [-0,052; 0,082], que inclui zero. No alvo de 20% o quadro se repete: +0,035, intervalo [-0,017; 0,078].
- A vantagem sobre a regra do abandono **não deve ser lida como mérito preditivo**. Abandono e evasão são negativamente relacionados em parte por construção (Spearman −0,24): a coorte esperada conta apenas aprovados e reprovados, então quem abandonou durante o ano já saiu do denominador. A correlação entre abandono e a razão coorte/matrícula é de −0,62. Escola com muito abandono chega ao ano seguinte com coorte menor e registra menos evasão adicional.
- Os modelos atingem o F1 **marcando positivos em excesso**: de 62% a 92% das escolas, contra 25% de positivos reais. A precisão fica entre 0,27 e 0,32, praticamente na prevalência.
- O que sobra de real é um **sinal fraco de ordenação**: os melhores modelos ficam entre 0,58 e 0,62 de ROC-AUC, acima do acaso, mas o conjunto todo vai de 0,51 a 0,62 e nenhum chega perto do necessário para uso operacional.

### Etapas 9 e 10 — evasão e previsão no país inteiro

A Etapa 6 respondeu à pergunta de previsão com 169 escolas de Rondônia e divisão temporal. As Etapas 9 e 10 refazem a pergunta com a base nacional e **validação geográfica**, que é o desenho mais exigente que os dados permitem.

A evasão foi calculada para **19.109 escolas** na transição 2023→2024, a única em que a matrícula por série existe no Censo nos dois anos. A evasão agregada do país foi de **4,51%**, com variação grande entre redes: Mato Grosso em 13,55%, Rondônia em 7,93% e São Paulo em **−3,53%**.

O valor negativo de São Paulo não é erro de conta: há escolas que terminaram com duas a três vezes a coorte esperada porque **absorveram alunos de outras que fecharam**. Isso levou a duas decisões no treino: escolas que terminam com mais de uma vez e meia a coorte esperada são descartadas, e o alvo passou a ser **relativo ao próprio estado** (quartil de maior evasão dentro da UF), o que neutraliza diferenças de política entre redes e mantém a prevalência em 25% em todo lugar. Sem isso o modelo aprenderia a distinguir São Paulo de Mato Grosso, não a reconhecer evasão.

**Partição por estado**, sem nenhuma sobreposição: 15 UFs treinam, cinco validam (MG, SC, CE, ES, MA) e sete são reservadas para a avaliação final (RO, MT, PE, RS, GO, PB, AM). Nenhuma escola dos estados de teste participa de qualquer escolha de parâmetro ou limiar. São 9.937 escolas de treino e 3.873 de teste, com 35 atributos por escola.

| Modelo | F1 | ROC-AUC | Diferença para o chute trivial | Supera? |
|---|---:|---:|---|:--:|
| Árvore de Decisão | 0,4375 | 0,6381 | +0,0359 · IC95 [+0,0167; +0,0551] | **sim** |
| KNN | 0,4317 | **0,6492** | +0,0301 · IC95 [+0,0098; +0,0494] | **sim** |
| Gaussian Naive Bayes | 0,4156 | 0,6158 | +0,0140 · IC95 [-0,0059; +0,0342] | não |

- **Este é o primeiro resultado positivo e estatisticamente consistente do projeto.** Árvore e KNN superam o chute trivial (F1 de 0,4016) com intervalo de confiança inteiramente acima de zero, em estados que os modelos nunca viram.
- O ROC-AUC do KNN é de **0,6492**, intervalo [0,6297; 0,6683], claramente acima do acaso. Os indicadores do INEP **contêm** informação sobre evasão.
- O desempenho varia bastante entre estados: ROC-AUC de 0,7512 em Goiás e 0,5918 em Pernambuco. Em Rondônia fica em 0,6084, perto da média.
- A regra do abandono, que um gestor usaria sem modelo, alcança F1 de 0,2278 e ROC-AUC de 0,4711, abaixo do acaso.

**O que mudou em relação às etapas anteriores.** Três coisas ao mesmo tempo: o volume saltou de centenas para dezenas de milhares de escolas, o alvo deixou de depender de reconstrução e passou a ser medido pelo Censo, e a busca de hiperparâmetros ficou muito mais larga. O ganho é real, mas modesto em termos práticos: a precisão do melhor modelo fica em 0,34 contra uma prevalência de 0,25, ou seja, entre as escolas apontadas uma em cada três de fato está no quartil crítico. **Continua insuficiente para decisão administrativa sobre uma escola específica**, e serve para priorizar listas, não para rotular escolas.

**Importante sobre o teste:** os resultados de 2025 já haviam sido examinados na etapa anterior, e tanto a inclusão da distorção quanto a do porte foram motivadas por essa análise. A Etapa 4 é a **terceira passada sobre o mesmo conjunto de avaliação**. Parâmetros, limiares e a forma de entrada do porte foram escolhidos apenas com a validação de 2023→2024, mas nenhuma das avaliações deve ser apresentada como validação cega independente nem como prova de generalização.

### Etapa A — validação externa e a migração para EJA

O INEP publica taxa de evasão nos [Indicadores de Fluxo Escolar](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-transicao), separando promoção, repetência, evasão e migração para EJA. `16_validar_externo.py` confronta o cálculo do projeto com essa fonte.

- **A reconstrução do projeto passa a validação.** A faixa estimada para Rondônia em 2021→2022 era de **16,5% a 18,6%**; o comparável oficial é de **18,3%**, dentro da faixa. É a primeira validação externa do projeto, e ela valida justamente a parte que o próprio README declarava mais frágil.
- O comparável soma evasão (13,7%) e migração para EJA (4,6%), ponderadas pela matrícula de 1ª e 2ª série, porque a coorte do projeto exclui a 3ª.
- **A 2ª série é o gargalo, não a 1ª.** Oficial de RO: evasão de 11,5% na 1ª série, **16,9% na 2ª** e 5,4% na 3ª; migração para EJA de 3,5%, **6,2%** e 1,8%. A coorte do projeto, decomposta sem aproximação, concorda: 6,91% em 1ª→2ª e **9,32%** em 2ª→3ª em Rondônia; 4,26% e **4,80%** no país.
- **Limites da fonte:** as taxas oficiais vão até 2021/2022 e **não existem por escola**, só por Brasil, região, UF e município. A transição 2023→2024, número principal do projeto, não tem contraparte oficial publicada.

### Etapa 11 — troca do método de classificação

`15_treinar_ampliado.py`. Os três algoritmos originais não eram adequados ao problema, e o diagnóstico é verificável nos modelos salvos:

- A **Árvore** produzia apenas **72 probabilidades distintas** para 3.873 escolas, e **173 das 200 escolas do topo** empatavam no valor de corte — a lista de prioridade saía do desempate, não do modelo.
- O **Naive Bayes** ajustava distribuição normal a **18 dos 35 atributos, que são binários 0/1**.
- O **KNN** media distância em 35 dimensões, pesando igualmente percentual de abandono e flag de quadra de esportes.

Entraram **HistGradientBoosting**, **Floresta Aleatória** (que já estava implementada e fora da lista) e **Regressão Logística** regularizada, sem nenhuma dependência nova. A seleção passou a ranquear por **PR-AUC** com desempate por precisão nas 200 primeiras, no lugar de F1 no limiar — que escolhia o modelo errado, já que a Árvore vencia em F1 e perdia feio no topo da lista.

Resultado: ROC-AUC de 0,6478 para **0,6721**, e todos os novos modelos passaram a dar 3.873 escores distintos com **1 empate**. Mas o acerto no topo não subiu, e a **Regressão Logística empatou com o gradient boosting** — indício de que não havia estrutura de interação sobrando nesses atributos.

### Etapa C — periferia e centro

`17_inse_periferia.py` integra o **INSE 2023** por escola, com **98,4% de cobertura**.

A leitura ingênua diria que escola pobre evade 2,3 vezes mais (7,15% no quartil de menor INSE contra 3,10% no de maior). **É falso, e é falácia de composição.** O INSE é quase um rótulo de estado: o Pará tem 71,7% das escolas no quartil mais pobre e Santa Catarina 85,6% no mais rico, e as UFs diferem enormemente em evasão por política de rede. **Dentro do mesmo estado a correlação média é de −0,0064**, variando de −0,15 a +0,24, com apenas 14 de 25 UFs no sinal esperado.

E **o interior evade mais que a capital** (5,67% contra 4,00%), com INSE praticamente igual — o contrário da intuição. Capital contra interior, vale dizer, não é centro contra periferia dentro da cidade: isso exigiria a coordenada da escola cruzada com setor censitário do IBGE.

### Etapa 13 — transferência dentro da mesma cidade

`18_evasao_municipal.py` agrega a coorte por município antes de dividir, o que faz a transferência interna se cancelar.

| Perda de alunos | Total |
|---|---:|
| somando só escolas que perderam | 352.857 |
| somando só municípios que perderam | 248.885 |
| **cancelado pela agregação** | **103.972 — 29,5% era transferência interna** |

**Quase um terço do que o nível da escola chama de evasão é transferência dentro da própria cidade.** A taxa nacional não muda (4,51%), porque as somas são as mesmas; o que muda é o rótulo de cada unidade, e é o rótulo que o modelo aprende.

Também se descobriu que o filtro da Etapa 10, ao descartar escolas com mais de 1,5× a coorte esperada, remove justamente as unidades de evasão negativa e **infla** a taxa nacional de 4,51% para 5,34%.

Para a previsão, porém, limpar o rótulo **não ajudou**: com 5.529 municípios no lugar de 18.472 escolas, o melhor ROC-AUC caiu para 0,6383. Melhorou a medição, não a previsão. E a pergunta muda, de "qual escola visitar" para "qual rede municipal priorizar".

### Etapa 12 — a trajetória da escola, e o modelo final

`19_trajetoria.py`. A base tem cinco anos por escola e todas as etapas anteriores liam **apenas o ano-base**: quatro anos de trajetória estavam intocados no próprio repositório. A etapa acrescenta **21 atributos** aos 35 de base — variação, tendência e volatilidade de seis indicadores entre 2021 e 2023, mais variação e tendência da matrícula. A janela para em 2023, porque o alvo é a transição 2023→2024.

| Modelo | PR-AUC | ROC-AUC | IC 95% do AUC | P@50 | P@200 | Ganho sobre a Etapa 11 |
|---|---:|---:|---|---:|---:|---:|
| **Floresta Aleatória** | **0,4331** | **0,6839** | [0,6650; 0,7031] | **0,7800** | 0,5750 | **+0,0190** |
| HistGradientBoosting | 0,4252 | 0,6813 | [0,6618; 0,7003] | 0,6000 | **0,5900** | +0,0092 |
| Regressão Logística | 0,4178 | 0,6769 | [0,6579; 0,6962] | 0,6200 | 0,5350 | +0,0052 |
| KNN | 0,4125 | 0,6645 | [0,6451; 0,6836] | 0,6400 | 0,5750 | +0,0167 |
| Árvore de Decisão | 0,3796 | 0,6443 | [0,6238; 0,6658] | 0,6400 | 0,5250 | +0,0043 |
| Naive Bayes | 0,3320 | 0,6212 | [0,6009; 0,6408] | 0,4000 | 0,3550 | +0,0054 |

- **Os seis modelos melhoraram; nenhum piorou.** É o maior ganho isolado do projeto.
- **Nas 50 escolas de maior escore, 39 estão de fato no quartil crítico** — 78,0% contra uma prevalência de 25,1%, ou **3,1 vezes** a taxa base.
- **Todos os seis superam o chute trivial com intervalo acima de zero**, contra cinco de seis na Etapa 11. A margem da Floresta, **+0,0643 [+0,0479; +0,0813]**, é a maior do projeto.
- O que pesou foi a escola **encolhendo ou crescendo** (`tend_log_matriculas` é o 3º atributo de maior peso, `var_log_matriculas` o 7º) e **o quanto ela oscila** (`vol_reprovacao_em` e `vol_distorcao_em`). A hipótese da volatilidade vinha da Etapa 4, que achou escolas pequenas oscilando 5,98 p.p. sem que o porte rendesse previsão: a oscilação em si rendeu, o porte apenas a sinalizava de forma indireta.
- A **calibração isotônica não ajudou**: ROC-AUC de 0,6826 contra 0,6839, e P@50 caindo de 0,78 para 0,74.
- O ROC-AUC de 0,70 **não foi alcançado** (0,6839), nem o P@200 de 0,65 (0,5750), nem o PR-AUC de 0,48 (0,4336).

### Etapa D — o mecanismo da 2ª série, nos 27 estados

`20_mecanismo_series.py`. A Etapa A mostrou que a 2ª série concentra a perda; esta etapa pergunta o que isso significa, estado por estado, separando três coisas que é fácil confundir: **mecanismo** (para onde os alunos vão, que os dados respondem), **explicação** (candidatas testáveis) e **motivo** (por que o aluno saiu, que **nenhum dado do INEP responde**).

**O achado.** Médias das 27 UFs, rede pública, 2021/2022, com os quatro destinos somando 100%:

| Destino | 1ª série | 2ª série | 3ª série |
|---|---:|---:|---:|
| promoção | 80,8% | **76,3%** | 88,9% |
| repetência | 7,2% | **5,9%** | 3,6% |
| evasão | 9,4% | **14,1%** | 6,5% |
| migração EJA | 2,5% | **3,7%** | 1,0% |

**A 2ª série reprova MENOS que a 1ª e ainda assim perde muito mais aluno.** Na 1ª série a escola segura o aluno em dificuldade reprovando-o; na 2ª a reprovação cai e a saída salta. Como os destinos somam 100%, é uma troca aritmética de retenção por saída, não coincidência de dois indicadores.

- A 2ª série é a de maior saída em **27 de 27** estados.
- A troca — reprova menos **e** perde mais que a 1ª — aparece em **25 de 27**; só RN e BA escapam.
- A saída da 2ª série vai de **8,8% no Paraná a 24,2% no Pará**. Por região: Norte 19,4%, Nordeste 18,2%, Centro-Oeste 17,8%, Sudeste 16,4%, Sul 14,5%.

**Duas explicações candidatas, descartadas.** A distorção idade-série não explica: dentro de cada UF, entre escolas, a correlação média é de −0,0161 e o sinal se divide 14 a 13 entre os estados. A migração para EJA não é história da 2ª série: ela responde por 20,8% da saída da 1ª e 20,3% da 2ª — fatia igual, e a 2ª simplesmente perde mais no total.

**Ressalvas que importam.** Todas as correlações são entre escolas ou entre estados, **nunca entre alunos**: se a distorção não aparece no nível da escola, isso não autoriza dizer que a idade não importa para o aluno, porque a agregação pode esconder o efeito. E a coorte do projeto aponta a 2ª série em só 13 de 27 UFs, contra 27 de 27 na fonte oficial — as duas medidas **não têm o mesmo denominador** (a oficial mede a perda entre quem *estava* na série; a do projeto, entre quem *deveria chegar* à seguinte), e os anos são diferentes.

**O que isso vale:** direcionamento. Quem for responder motivo — questionário, entrevista, busca ativa — agora sabe que o lugar é a 2ª série, em todos os estados, e que a pergunta certa não é "por que o aluno é reprovado" mas **"por que ele não é nem reprovado nem promovido, e simplesmente sai"**.

## Começar rápido

Quem só quer rodar deve seguir o [COMECE_AQUI.md](COMECE_AQUI.md):

| Sistema | O que fazer |
|---|---|
| Windows | dois cliques em `executar.bat` |
| Linux ou macOS | `./executar.sh` |
| Qualquer um | `python executar.py` |

O programa monta o ambiente virtual sozinho na primeira execução, instala as dependências e abre um menu com as opções (rodar tudo, calcular a evasão, treinar os modelos, gerar o relatório, montar a base nacional). Também aceita atalhos sem menu: `python executar.py tudo`, `evasao`, `modelos`, `relatorio`, `nacional` ou `checar`.

Nada disso exige os ZIPs do INEP: sem eles o programa avisa e roda tudo o que depende apenas dos CSVs já versionados.

## Começar no Windows / VS Code (passo a passo manual)

1. Extraia o ZIP, abra a pasta `Radar_Permanencia_Dados_Reais` no VS Code.
2. No terminal PowerShell, execute:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 05_comparar_modelos_tdi.py
.\.venv\Scripts\python.exe 07_comparar_modelos_porte.py
.\.venv\Scripts\python.exe 08_calcular_evasao.py
.\.venv\Scripts\python.exe 09_validar_evasao.py
```

Em Linux ou macOS, troque `.\.venv\Scripts\python.exe` por `.venv/bin/python`.

Os arquivos filtrados já estão incluídos. **Não precisa baixar novamente os ZIPs nacionais** para treinar.

Opcionalmente, para reproduzir a extração dos quatro arquivos TDI originais, coloque `TDI_2021_ESCOLAS.zip`, `TDI_2022_ESCOLAS.zip`, `TDI_2023_ESCOLAS.zip`, `TDI_2024_ESCOLAS.zip` na pasta `originais/` e execute:

```powershell
.\.venv\Scripts\python.exe 04_integrar_tdi.py
.\.venv\Scripts\python.exe 05_comparar_modelos_tdi.py
```

Para reproduzir a extração do porte escolar, coloque `microdados_censo_escolar_2021.zip` até `microdados_censo_escolar_2024.zip` em `originais/` e execute:

```powershell
.\.venv\Scripts\python.exe 06_integrar_porte.py
.\.venv\Scripts\python.exe 07_comparar_modelos_porte.py
```

Cada pacote do Censo tem cerca de 30 MB: desde 2021 o INEP publica apenas o arquivo por escola (`microdados_ed_basica_AAAA.csv`), sem microdados individualizados.

Para reproduzir também a extração original das taxas de rendimento, coloque os cinco ZIPs `tx_rend_escolas_2021.zip` até `tx_rend_escolas_2025.zip` em `originais/` e execute `01_extrair_inep.py` antes de `04_integrar_tdi.py`.

### Base nacional (Etapa 7)

As etapas 1 a 6 usam apenas Rondônia, 206 escolas. Os arquivos do INEP sempre foram nacionais e o recorte estadual era só um filtro. `11_extrair_nacional.py` lê tudo e chega a **100.705 registros escola-ano em 27 UFs**, cerca de **20 mil escolas** por ano, quase cem vezes o recorte original. A extração leva aproximadamente três minutos.

Como teste de sanidade, as 1.040 linhas de Rondônia na base nacional conferem com a base local, sem nenhuma divergência nas colunas de rendimento.

Além do que já era extraído, o Censo entrega **22 atributos de estrutura da escola**: matrículas em tempo integral, docentes, turmas, internet, biblioteca, laboratórios, quadra, refeitório, alimentação, água potável, esgoto, energia, banheiro, acessibilidade e equipamento multimídia. O tempo integral importa em especial porque escolas de jornada ampliada e militares concentram saída de alunos que é transferência, e não evasão.

Isso abriu o caminho para **treinar em um conjunto de estados e avaliar em outro**, feito nas Etapas 9 e 10, que é a validação cega que o projeto vinha pedindo desde a Etapa 4.

### Relatório visual (Etapa 8)

`14_relatorio.py` consolida os resultados num arquivo HTML único, com os gráficos embutidos, que abre em qualquer navegador sem servidor. Toda métrica aparece ao lado da referência que precisa superar, e os valores estimados aparecem como faixa.

Os scripts mostram o andamento no terminal por meio de `painel.py`: etapas numeradas, barra de progresso com tempo decorrido e estimativa, e tabelas de resultado. Quando a saída é redirecionada para arquivo, cores e reescrita de linha são desligadas e sobra um log limpo.

### Onde baixar os arquivos de origem

Os ZIPs nacionais não vão para o repositório, por tamanho. Todos saem do portal do INEP:

| Arquivo | Endereço |
|---|---|
| `tx_rend_escolas_AAAA.zip` | `https://download.inep.gov.br/informacoes_estatisticas/indicadores_educacionais/AAAA/tx_rend_escolas_AAAA.zip` |
| `TDI_AAAA_ESCOLAS.zip` | `https://download.inep.gov.br/informacoes_estatisticas/indicadores_educacionais/AAAA/TDI_AAAA_ESCOLAS.zip` |
| `microdados_censo_escolar_AAAA.zip` | `https://download.inep.gov.br/dados_abertos/microdados_censo_escolar_AAAA.zip` |

Com os treze arquivos em `originais/` (rendimento 2021–2025, distorção 2021–2024 e Censo 2021–2024), o pipeline roda de ponta a ponta nesta ordem: `01` → `04` → `06` → `02` → `03` → `05` → `07` → `08` → `09`.

O servidor do INEP não envia o certificado intermediário da cadeia TLS, o que faz `curl` e bibliotecas HTTP recusarem a conexão. O intermediário está publicado em `http://secure.globalsign.com/cacert/rnpicpedugr46ovtlsca2025.crt` e, anexado ao pacote de certificados do sistema, resolve o problema sem desligar a verificação.

## Estrutura

| Arquivo | Função |
|---|---|
| `01_extrair_inep.py` | Extrai taxas de rendimento do INEP (opcional; ZIPs nacionais não incluídos) |
| `02_analisar_e_treinar.py` | Reproduz o primeiro experimento com indicadores de rendimento |
| `03_diagnostico_priorizacao.py` | Analisa priorização do experimento inicial |
| `04_integrar_tdi.py` | Extrai os quatro ZIPs de distorção e integra por código INEP e ano |
| `05_comparar_modelos_tdi.py` | Treina os seis cenários (3 algoritmos × 2 conjuntos de variáveis) e compara métricas |
| `06_integrar_porte.py` | Extrai matrículas do Censo Escolar, confere o MD5 oficial e integra por código INEP e ano |
| `07_comparar_modelos_porte.py` | Treina os doze cenários (3 algoritmos × 4 conjuntos) e mede o efeito do porte |
| `08_calcular_evasao.py` | Calcula a taxa de evasão inter-anual por escola, município e rede |
| `09_validar_evasao.py` | Testes do cálculo de evasão; recalcula por caminho independente |
| `10_modelar_evasao.py` | Treina os 3 algoritmos para prever evasão e compara com referências sem modelo |
| `11_extrair_nacional.py` | Monta a base nacional: todas as escolas estaduais de EM do país, com atributos de estrutura |
| `12_evasao_nacional.py` | Calcula a evasão para as 27 UFs |
| `13_treinar_nacional.py` | Treina os 3 algoritmos com busca ampla e validação entre estados |
| `14_relatorio.py` | Gera o relatório HTML com gráficos embutidos |
| `15_treinar_ampliado.py` | Etapa 11: troca o método por gradient boosting e seleciona por PR-AUC |
| `16_validar_externo.py` | Etapa A: confronta a evasão com as taxas oficiais do INEP e separa a EJA |
| `17_inse_periferia.py` | Etapa C: integra o INSE 2023 e testa periferia contra centro |
| `18_evasao_municipal.py` | Etapa 13: agrega por município e mede a transferência interna |
| `19_trajetoria.py` | Etapa 12: acrescenta a trajetória de 2021 a 2023 e treina o modelo final |
| `20_mecanismo_series.py` | Etapa D: o mecanismo da 2ª série comparado nos 27 estados |
| `ROTEIRO.md` | Documento de trabalho: metas, etapas, resultados e vereditos de cada uma |
| `painel.py` | Painel de acompanhamento no terminal usado pelos scripts |
| `executar.py` | Ponto de entrada único: monta o ambiente, mostra o menu e roda os passos |
| `executar.bat` / `executar.sh` | Atalhos para Windows e para Linux/macOS |
| `COMECE_AQUI.md` | Guia curto de primeira execução, para quem não usa Python |
| `dados/ro_estaduais_em_2021_2025.csv` | Recorte de rendimento por escola |
| `dados/tdi_ro_estaduais_2021_2024.csv` | Recorte de distorção por escola |
| `dados/porte_ro_estaduais_2021_2024.csv` | Recorte de matrículas por escola |
| `dados/ro_rendimento_tdi_integrados.csv` | Base integrada com distorção |
| `dados/ro_rendimento_tdi_porte_integrados.csv` | Base integrada com distorção e porte |
| `dados/transicoes_escolas_com_tdi.csv` | Exemplos de entrada e alvo, ano a ano |
| `dados/transicoes_escolas_com_porte.csv` | Os mesmos exemplos, acrescidos das variáveis de porte |
| `dados/evasao_escolas.csv` | Taxa de evasão por escola e transição, com coorte esperada e observada |
| `resultados/etapa3_metricas_comparacao.csv` | Métricas dos seis cenários da Etapa 3 |
| `resultados/etapa3_diferencas.csv` | Mudança das métricas após incluir TDI |
| `resultados/etapa3_predicoes_teste_2025.csv` | Classificações e escores não calibrados, para análise exploratória |
| `resultados/etapa3_resumo.json` | Parâmetros, divisão temporal, amostra, limitações e resultados |
| `resultados/etapa3_relatorio_para_artigo.md` | Texto preliminar da Etapa 3 |
| `resultados/etapa4_metricas_comparacao.csv` | Métricas dos doze cenários da Etapa 4 |
| `resultados/etapa4_diferencas.csv` | Efeito do porte sobre os conjuntos original e com TDI |
| `resultados/etapa4_predicoes_teste_2025.csv` | Classificações e escores de todos os cenários da Etapa 4 |
| `resultados/etapa4_resumo.json` | Parâmetros, escolha da forma do porte, descritiva e limitações |
| `resultados/etapa4_relatorio_para_artigo.md` | Texto preliminar da Etapa 4 |
| `resultados/cobertura_porte.json` | Cobertura da junção com o Censo Escolar |
| `resultados/evasao_resumo.json` | Evasão por transição, calibração, limitações e escolas que encerraram oferta |
| `resultados/evasao_por_municipio.csv` | Evasão agregada por município |
| `graficos/evasao_rede_e_escolas.png` | Evasão da rede por transição e distribuição por escola |
| `resultados/etapa6_metricas_evasao.csv` | Métricas dos 18 cenários da Etapa 6 |
| `resultados/etapa6_comparacao_com_regra.csv` | Modelo escolhido contra a regra do abandono e o chute trivial |
| `resultados/etapa6_resumo.json` | Alvos, limiares por ano, relação abandono-evasão e limitações |
| `graficos/etapa6_previsao_evasao.png` | F1 por algoritmo e conjunto, com as duas linhas de referência |
| `dados/nacional_integrado.csv.gz` | Base nacional: 100.705 registros escola-ano, 27 UFs (comprimida) |
| `dados/evasao_nacional.csv.gz` | Evasão de 19.109 escolas na transição medida |
| `resultados/etapa10_nacional.json` | Partição por estado, busca de parâmetros, métricas e intervalos |
| `resultados/etapa10_metricas.csv` | Métricas dos três algoritmos nos estados reservados |
| `graficos/etapa10_nacional.png` | F1 e ROC-AUC nos estados nunca vistos |
| `resultados/cobertura_nacional.json` | Cobertura da base nacional por UF e lista de atributos novos |
| `resultados/relatorio.html` | Relatório visual consolidado, abre no navegador |
| `graficos/etapa3_comparacao_original_tdi.png` | Gráfico comparativo da Etapa 3 |
| `graficos/etapa4_comparacao_porte.png` | Gráfico comparativo da Etapa 4 |
| `modelos/Etapa3_*_TDI.joblib` | Modelos ajustados com TDI |
| `modelos/Etapa4_*_{log,bruto}.joblib` | Modelos ajustados com TDI e porte |

## Método

**Unidade de análise:** escola-ano. **Recorte:** escolas estaduais de Ensino Médio de Rondônia.

**Alvo:** 1 se `abandono(t+1) − abandono(t) >= 3 pontos percentuais`; 0 caso contrário.

**Conjunto original (5 atributos):** abandono total, reprovação total, abandono da 1ª série, reprovação da 1ª série, localização rural/urbana.

**Conjunto ampliado (7 atributos):** os cinco anteriores + distorção idade-série total do Ensino Médio + distorção da 1ª série.

**Conjunto com porte (9 atributos):** os sete anteriores + matrículas de Ensino Médio + matrículas totais da educação básica, ambas do Censo do ano-base.

**Treino:** 2021→2022 e 2022→2023. **Validação:** 2023→2024. **Avaliação:** 2024→2025. Ajuste de hiperparâmetros, limiares de classificação e escolha da forma de entrada do porte (contagem bruta ou logarítmica) feitos somente na validação; pré-processamento (imputação, padronização para KNN e NB) dentro de `Pipeline` para evitar vazamento. Após seleção, re-treino em treino + validação e avaliação em 2025. Nos três algoritmos a forma logarítmica obteve F1 de validação igual ou superior à bruta e foi a escolhida.

**Modelos:** Árvore de Decisão, KNN e Gaussian Naive Bayes, com configurações pequenas para CPU.

**Previsão de evasão (Etapa 6):** treino 2021→2022, validação 2022→2023, teste 2023→2024. Mesmos três algoritmos, em três conjuntos de atributos do ano-base. Só entram escolas com coorte esperada de ao menos 20 alunos. Além das referências triviais, o desempenho é comparado com a regra que um gestor usaria sem modelo: ordenar as escolas pelo abandono do ano-base.

**Evasão (Etapa 5):** unidade escola-ano, medida por coorte das séries 2 e 3, conforme a fórmula apresentada acima. A taxa da rede é a razão entre as somas de esperado e observado, não a média das taxas das escolas, para que escolas grandes pesem proporcionalmente. Os mesmos números são calculados por município e para a rede inteira, onde as transferências internas se cancelam.

## Limitações para o artigo

1. Os modelos ainda têm baixo desempenho, com muitos falsos negativos e falsos positivos; **não utilizar para classificar escolas reais em decisões administrativas**.
2. O período de avaliação de 2025 já foi analisado nos experimentos anteriores; os resultados da Etapa 4 vêm da **terceira passada** sobre o mesmo teste, com otimismo acumulado maior que o da Etapa 3.
3. A amostra é pequena, com mudanças importantes na prevalência anual de piora e possível influência do período pós-pandemia.
4. O porte escolar foi integrado e testado (Etapa 4): escolas pequenas oscilam mais, mas a relação com a piora é fraca e não monotônica, e o indicador não melhorou os modelos.
5. Atributos de um ano só permitem previsão **após a disponibilização dos dados daquele ano**, não alertas em tempo real.
6. A correlação entre indicadores não prova relação causal; os escores não são probabilidades calibradas.
7. Os intervalos bootstrap para a diferença de F1 foram calculados com as previsões fixas do teste, sem refazer treinamento; são medidas exploratórias de incerteza.
8. Na evasão, uma transferência entre escolas aparece como evasão no nível da escola; por isso o número da rede é mais confiável que o de uma escola isolada, e alunos que migram para a EJA ou para outra rede também contam como evasão.
9. A evasão de 2021→2022 e 2022→2023 depende de matrícula por série reconstruída e é apresentada como faixa; a correção de viés tem um único ponto de ancoragem e não sustenta valor pontual.
10. A Etapa 10 avalia uma única transição, 2023→2024; o resultado é validado no espaço, entre estados, mas ainda não no tempo.
11. Na Etapa 6 há uma safra por partição, o que torna a seleção de modelo instável e os intervalos largos; o alvo relativo fixa a prevalência e informa quais escolas estão no topo do ano, não quanta evasão houve.
12. F1 isolado pode indicar melhora sem ganho informacional: o melhor resultado da Etapa 4 tem F1 maior e ROC-AUC de 0,50, porque apenas classifica mais escolas como positivas.

## Próxima decisão

Para o prazo do seminário, o conjunto atual já permite apresentar metodologia, comparação e limitações, com dois indicadores adicionais testados e documentados, um com ganho modesto (distorção) e outro sem ganho (porte), e com a evasão escolar calculada e verificada por testes.

A Etapa 6 fechou a pergunta de previsão com o alvo certo: mesmo prevendo evasão diretamente, e mesmo testando na safra medida pelo Censo, os indicadores do INEP não sustentam um classificador útil. Os modelos batem com folga a regra do abandono, mas não superam o chute trivial, e o que resta é um sinal fraco de ordenação (ROC-AUC de 0,51 a 0,62, conforme o algoritmo).

Isso fecha um resultado negativo consistente em três frentes independentes: distorção idade-série, porte escolar e agora evasão como alvo. A conclusão defensável é que **indicadores agregados anuais por escola não bastam** para antecipar, em nível de escola, quem vai perder alunos.

A Etapa 10 fechou a validação cega: com a base nacional, Árvore e KNN superam o chute trivial em sete estados nunca vistos, com intervalo acima de zero, e o ROC-AUC chega a 0,6492. A leitura correta não é que o problema foi resolvido, e sim que **o sinal existe e só aparece com volume**. Em 169 escolas ele se perde no ruído; em quase quatro mil ele se mede.

### O que as Etapas A a 13 acrescentaram

Quatro ataques independentes ao mesmo teto de previsão, com resultados muito diferentes entre si:

| Ataque | Etapa | Resultado |
|---|---|---|
| trocar o algoritmo | 11 | ROC-AUC 0,6478 → 0,6721 (**+0,024**) |
| acrescentar o nível socioeconômico | C | **sem efeito** — o gradiente aparente era composição por estado |
| limpar o rótulo da transferência interna | 13 | 0,6721 → 0,6383 (**não melhorou** a previsão) |
| usar a trajetória de quatro anos | 12 | 0,6721 → **0,6839**, e P@50 de 0,60 → **0,78** |

A leitura honesta: o teto de ROC-AUC 0,70 **não foi rompido**, mas também **não está provado que seja intransponível** — havia informação não usada dentro do próprio repositório, e ela rendeu o maior ganho isolado do projeto. O que está esgotado é a troca de algoritmo, não necessariamente o dado.

As três contribuições mais sólidas do projeto, porém, não dependem de o modelo ser bom:

1. **A medição foi validada contra a fonte oficial** e passou (18,3% oficial dentro da faixa de 16,5%–18,6% estimada).
2. **Um quarto do que se chamava evasão é migração para EJA**, e quase um terço da perda no nível da escola é transferência dentro da mesma cidade. São dois vieses quantificados que qualquer trabalho sobre evasão com dados do INEP precisa tratar.
3. **A regra do abandono, que um gestor usaria sem modelo, tem ROC-AUC de 0,4711 — abaixo do acaso.** O indicador que o INEP publica e que está na mão de todo secretário ordena ao contrário. Para política pública isso vale mais que qualquer F1 deste projeto.

### Próximos passos, nesta ordem

1. **Quando o Censo Escolar de 2025 for publicado**, a transição 2024→2025 vira uma segunda safra medida e permite checar se o modelo se sustenta no tempo, não só no espaço. É o único caminho que remove o limite estrutural de hoje: toda a avaliação repousa sobre **uma única transição**.
2. **Estender a janela da trajetória** além de três anos, aproveitando que ela já se mostrou a direção mais produtiva.
3. **Geolocalização via Catálogo de Escolas do INEP**, cruzada com setor censitário e aglomerado subnormal do IBGE, para testar periferia geográfica de verdade — a Etapa C só conseguiu aproximar com capital contra interior.
4. Testar **regressão da taxa contínua** no lugar da classificação em quartil, para não jogar fora a informação do alvo num binário.

Já testados e **sem necessidade de repetir**: INSE (Etapa C), calibração de probabilidade (Etapa 12), separar tempo integral (`prop_integral` é hoje o atributo de maior peso do modelo final), e trocar de algoritmo (Etapa 11).

## Fontes

- INEP. Taxas de Rendimento Escolar — Escolas, 2021–2025. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-rendimento-escolar
- INEP. Taxas de Distorção Idade-Série — Escolas, 2021–2024. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-distorcao-idade-serie
- INEP. Microdados do Censo Escolar da Educação Básica, 2021–2024. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-escolar
- INEP. Taxas de Transição Escolar entre Anos Letivos (Indicadores de Fluxo Escolar), 2021/2022. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-transicao
- INEP. Indicador de Nível Socioeconômico (INSE) por escola, 2023. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/nivel-socioeconomico
- INEP. Indicador de Nível Socioeconômico do Saeb 2021 — Nota Técnica. https://download.inep.gov.br/publicacoes/institucionais/estatisticas_e_indicadores/indicador_nivel_socioeconomico_saeb_2021_nota_tecnica.pdf
- INEP. Dicionário de Indicadores Educacionais — Fórmulas de Cálculo. https://download.inep.gov.br/publicacoes/institucionais/estatisticas_e_indicadores/dicionario_de_indicadores_educacionais_formulas_de_calculo.pdf
