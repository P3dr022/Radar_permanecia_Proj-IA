# Previsão de evasão no ensino médio com aprendizado de máquina

**Validação entre estados, curvas de aprendizado e o teto dos indicadores públicos do INEP**

**Projeto idealizado pelos dicentes Thelio de Sousa, Walace Cardoso, Pedro Sampaio.**

Estudo experimental de classificação supervisionada sobre **18.472 escolas estaduais de ensino
médio em 27 unidades da federação**, com dados abertos do INEP. Seis algoritmos, 56 atributos,
185 configurações de hiperparâmetros por experimento e **validação entre estados**: o modelo
treina em um conjunto de unidades da federação e é avaliado em outro, que nunca participa de
nenhuma escolha.

O resultado principal é **positivo e modesto**, e o trabalho vai além de reportá-lo: diagnostica
de onde vem o seu limite, quantificando **ruído de rótulo**, **confundimento** e **saturação da
curva de aprendizado**.

---

## 1 · Problema e formulação

**Tarefa.** Classificação binária. Dada uma escola e seus indicadores em 2023, prever se ela
estará no **quartil de maior evasão da própria unidade da federação** na transição 2023→2024.

**Por que o alvo é relativo à UF.** A taxa bruta de evasão não é comparável entre redes: Mato
Grosso fecha a transição em 13,55% e São Paulo em **−3,53%**, porque há escolas paulistas que
terminaram com duas a três vezes a coorte esperada ao absorver alunos de outras que fecharam.
Um alvo absoluto faria o modelo aprender a distinguir São Paulo de Mato Grosso em vez de
reconhecer evasão. O quartil intra-UF mantém a **prevalência fixa em 25,1%** em todo lugar.

**Como a evasão é calculada.** Por coorte, entre anos letivos, restrita às séries 2 e 3 do ano
seguinte, porque só nelas o fluxo é fechado — ingressantes novos entram na 1ª série e
contaminariam a conta:

```
esperado(t+1)  = m1(t)·a1(t) + m2(t)·(r2(t)+a2(t)) + m3(t)·r3(t)
observado(t+1) = m2(t+1) + m3(t+1)
evasão         = (esperado − observado) / esperado
```

**Validado contra a fonte oficial.** O INEP publica taxa de evasão nos Indicadores de Fluxo
Escolar. A faixa que este projeto estimava para Rondônia em 2021→2022 era de **16,5% a 18,6%**;
o comparável oficial é **18,3%** — dentro da faixa. É validação externa, e ela aprova a
reconstrução por frações de série.

**O que a grandeza de fato mede.** Os indicadores oficiais separam quatro destinos que somam
100%: promoção, repetência, evasão e **migração para EJA**. O cálculo acima não tem a categoria
EJA, então conta como evadido quem saiu do ensino médio regular para a educação de jovens e
adultos — **25,3% da saída em Rondônia**. A grandeza correta é **saída do ensino médio regular**,
e é assim que deve ser citada. Corrigir por escola não é possível: o INEP publica a taxa de EJA
apenas agregada por UF.

---

## 2 · Dados e atributos

| Fonte do INEP | Uso |
|---|---|
| Taxas de Rendimento Escolar por Escola, 2021–2025 | aprovação, reprovação e abandono, totais e por série |
| Taxas de Distorção Idade-Série por Escola, 2021–2024 | distorção total e por série |
| Microdados do Censo Escolar da Educação Básica, 2021–2024 | matrícula por série, docentes, turmas e 22 atributos de estrutura |
| Taxas de Transição Escolar entre Anos Letivos, 2021/2022 | validação externa e decomposição por série |
| Indicador de Nível Socioeconômico (INSE) por escola, 2023 | perfil socioeconômico do alunado |

**100.705 registros escola-ano**, cerca de 20 mil escolas por ano. Depois dos filtros de coorte
mínima (20 alunos) e descarte de absorção, restam **18.472 exemplos** com evasão medida.

**56 atributos**, em cinco grupos:

| Grupo | Nº | Exemplos |
|---|---:|---|
| rendimento | 8 | abandono e reprovação, totais e por série |
| distorção idade-série | 4 | `distorcao_em`, `distorcao_1a`, `distorcao_2a`, `distorcao_3a` |
| porte e proporções | 5 | `log_matriculas`, `alunos_por_turma`, `prop_integral` |
| infraestrutura | 18 | internet, biblioteca, laboratório, quadra, água potável, acessibilidade |
| **trajetória** | **21** | variação, tendência e volatilidade de 2021 a 2023 |

A trajetória é a contribuição de atributos do trabalho. A base tem cinco anos por escola e as
versões anteriores do pipeline liam **apenas a linha do ano-base**: quatro anos de história
estavam sem uso. Para cada um de seis indicadores entram três resumos — variação do último ano,
tendência por mínimos quadrados e volatilidade (desvio padrão) —, mais variação e tendência do
log da matrícula e o número de anos em que a escola aparece.

**Vazamento.** A janela da trajetória **para em 2023**, porque o alvo é a transição 2023→2024.
Usar 2024 ou 2025 em qualquer atributo vazaria informação do alvo.

---

## 3 · Desenho experimental

**Validação entre estados**, sem nenhuma sobreposição:

| Grupo | UFs | Escolas | Prevalência |
|---|---|---:|---:|
| treino | 15 unidades da federação | 9.937 | 25,1% |
| validação | MG, SC, CE, ES, MA | 4.662 | 25,1% |
| **teste** | **RO, MT, PE, RS, GO, PB, AM** | **3.873** | 25,1% |

Nenhuma escola dos sete estados de teste participa de qualquer escolha de parâmetro ou limiar.
É o desenho mais exigente que os dados permitem: mede **generalização fora da distribuição**,
porque estados diferentes têm políticas de rede diferentes.

**Por que não validação temporal.** A matrícula por série só existe no Censo a partir de 2023, e
o Censo de 2025 não foi publicado. Há **uma única transição medida**, 2023→2024, então não é
possível treinar num ano e testar em outro. Essa é a limitação estrutural do trabalho.

**Honestidade sobre o teste.** Os estados reservados já foram examinados em etapas anteriores do
projeto. Parâmetros e limiares saem apenas da validação, mas nenhuma avaliação aqui deve ser
apresentada como validação cega independente.

---

## 4 · Modelos e critério de seleção

**Seis algoritmos**, todos do scikit-learn, sem nenhuma dependência de modelagem fora dele:

| Algoritmo | Papel | Pré-processamento |
|---|---|---|
| `HistGradientBoostingClassifier` | proposto | nenhum — trata `NaN` nativamente |
| `RandomForestClassifier` | proposto | imputação por mediana com indicador |
| `LogisticRegression` (L2) | referência linear interpretável | imputação + padronização |
| `DecisionTreeClassifier` | referência histórica | imputação |
| `KNeighborsClassifier` | referência histórica | imputação + padronização |
| `GaussianNB` | referência histórica | imputação + padronização |

**185 configurações** de hiperparâmetros por experimento, mais varredura de limiar de 0,15 a 0,85.

**O critério de seleção é PR-AUC, com desempate por precisão nas 200 primeiras** — não F1. Essa
troca corrige um desalinhamento entre o que se otimiza e o que se usa, e não é ajuste fino:
selecionando por F1, a Árvore de Decisão vencia (0,4375 contra 0,4317 do KNN) enquanto acertava
muito menos no topo da lista (P@200 de 0,3950 contra 0,5600). Como o uso pretendido é entregar
uma lista de prioridade de visita, **o que importa é o acerto no topo, não no limiar**.

**Linhas de base.** Toda métrica aparece ao lado da referência que precisa superar: o
**classificador trivial** (marcar todas as escolas, F1 de 0,4016) e a **regra de domínio** que um
gestor usaria sem modelo — priorizar pelo quartil superior de abandono. Diferenças vêm com
**intervalo de confiança por bootstrap** de 2.000 reamostragens.

---

## 5 · Resultados

Sete estados nunca vistos, 3.873 escolas, prevalência de 25,1%:

| Modelo | PR-AUC | ROC-AUC | IC 95% do AUC | P@50 | P@200 | F1 − trivial | IC 95% |
|---|---:|---:|---|---:|---:|---:|---|
| **Floresta Aleatória** | **0,4331** | **0,6839** | [0,6650; 0,7031] | **0,7800** | 0,5750 | **+0,0643** | [+0,0479; +0,0813] |
| HistGradientBoosting | 0,4252 | 0,6813 | [0,6618; 0,7003] | 0,6000 | **0,5900** | +0,0492 | [+0,0371; +0,0617] |
| Regressão Logística | 0,4178 | 0,6769 | [0,6579; 0,6962] | 0,6200 | 0,5350 | +0,0604 | [+0,0447; +0,0763] |
| KNN | 0,4125 | 0,6645 | [0,6451; 0,6836] | 0,6400 | 0,5750 | +0,0408 | [+0,0253; +0,0560] |
| Árvore de Decisão | 0,3796 | 0,6443 | [0,6238; 0,6658] | 0,6400 | 0,5250 | +0,0319 | [+0,0158; +0,0475] |
| Naive Bayes | 0,3320 | 0,6212 | [0,6009; 0,6408] | 0,4000 | 0,3550 | +0,0311 | [+0,0175; +0,0438] |
| *regra do abandono* | — | *0,4711* | — | — | — | *−0,1738* | — |

**Os seis modelos superam o classificador trivial com intervalo de confiança inteiramente acima
de zero.** A regra de domínio tem ROC-AUC de **0,4711 — abaixo do acaso**: ela ordena ao
contrário.

**O número que importa para o uso:** nas 50 escolas de maior escore, **39 estão de fato no
quartil crítico** — 78,0% contra 25,1% de uma lista ao acaso, ou **3,1 vezes** a taxa base.

### Metas fixadas antes da execução

| Métrica | Alvo | Obtido | |
|---|---:|---:|:--|
| P@50 | 0,75 | **0,7800** | **atingida** |
| P@200 | 0,65 | 0,5750 | não |
| ROC-AUC | 0,70 | 0,6839 | não |
| PR-AUC | 0,48 | 0,4336 | não |

**Uma de quatro.** O critério de decisão de cada etapa foi registrado no `ROTEIRO.md` antes de
rodar, e os scripts imprimem o próprio veredito, para não depender de leitura otimista.

### Interpretabilidade

Atributos de maior peso na Floresta Aleatória:

| Atributo | Peso | Origem |
|---|---:|---|
| `prop_integral` | 0,1594 | base |
| `log_matriculas` | 0,0688 | base |
| **`tend_log_matriculas`** | 0,0679 | **trajetória** |
| `alunos_por_docente` | 0,0522 | base |
| `log_matriculas_bas` | 0,0469 | base |
| `alunos_por_turma` | 0,0339 | base |
| **`var_log_matriculas`** | 0,0312 | **trajetória** |
| `distorcao_em` | 0,0250 | base |

Quatro dos doze maiores vêm da trajetória, e medem duas coisas coerentes: a escola **encolhendo
ou crescendo** (tendência e variação da matrícula) e **o quanto ela oscila** (volatilidade da
reprovação e da distorção). A hipótese da volatilidade veio de um achado anterior do projeto —
escolas pequenas oscilam 5,98 p.p. no abandono contra 3,78 a 4,30 nas demais — sem que o porte
rendesse previsão. A oscilação em si rendeu; o porte apenas a sinalizava de forma indireta.

### Calibração de probabilidade

Testada separadamente no modelo vencedor, para não confundir duas mudanças na mesma medição:

| Floresta Aleatória | PR-AUC | ROC-AUC | P@50 | P@200 |
|---|---:|---:|---:|---:|
| sem calibração | 0,4331 | **0,6839** | **0,7800** | 0,5750 |
| com calibração isotônica | 0,4336 | 0,6826 | 0,7400 | 0,5750 |

**Não ajudou.** O desalinhamento entre a escala de probabilidade da validação e a do modelo
re-treinado em treino+validação existe, mas corrigi-lo com isotônica piora o topo da lista.

---

## 6 · De onde vem o teto

Esta é a contribuição metodológica do trabalho. Reportar ROC-AUC de 0,68 e parar seria deixar a
pergunta mais importante sem resposta: **por que não é mais?** Quatro frentes de diagnóstico.

### 6.1 Ruído de rótulo

Duas contaminações mensuráveis no alvo, e nenhum algoritmo supera rótulo errado.

**Migração para EJA.** Em Rondônia, **25,3%** do que se chamava evasão é saída para a EJA — de
alunos que continuam estudando. É da ordem de um quarto do rótulo.

**Transferência entre escolas da mesma cidade.** Somando a coorte de todas as escolas do
município antes de dividir, a transferência interna se cancela — a escola que perdeu tem
observado abaixo do esperado, a que recebeu tem acima:

| Perda de alunos | Total |
|---|---:|
| somando só escolas que perderam | 352.857 |
| somando só municípios que perderam | 248.885 |
| **cancelado pela agregação** | **103.972 — 29,5% era transferência interna** |

Quase um terço. A taxa nacional não muda (4,51%), porque as somas são as mesmas; o que muda é o
**rótulo de cada unidade**, e é o rótulo que o modelo aprende.

**Treinar com o rótulo limpo não melhorou a previsão.** Com 5.529 municípios no lugar de 18.472
escolas, o melhor ROC-AUC caiu para 0,6383, e só um dos seis modelos superou o trivial com
intervalo acima de zero — as unidades caíram para 1.387 no teste e os intervalos alargaram. O
rótulo é ruidoso, mas limpá-lo por agregação troca ruído por variância.

**Achado colateral:** o filtro que descarta escolas com mais de 1,5× a coorte esperada remove
justamente as unidades de evasão negativa, e por isso **infla** a taxa nacional de 4,51% para
5,34%.

### 6.2 Confundimento

O **INSE 2023** por escola foi integrado com **98,4% de cobertura** (18.179 de 18.472), sem viés
aparente de cobertura. A leitura ingênua é tentadora:

| Quartil de INSE | Escolas | Evasão agregada | Mediana por escola |
|---|---:|---:|---:|
| Q1 (menor INSE) | 4.545 | **7,15%** | 6,99% |
| Q2 | 4.476 | 7,25% | 8,17% |
| Q3 | 4.562 | 3,98% | 7,94% |
| Q4 (maior INSE) | 4.596 | **3,10%** | 6,67% |

Escola pobre evadindo 2,3 vezes mais. **É correlação espúria por composição de grupo.** O INSE é
quase um rótulo de estado: o Pará tem 71,7% das escolas no quartil mais pobre e Santa Catarina
85,6% no mais rico, e as UFs diferem enormemente em evasão. Controlando pela UF:

| Spearman INSE × evasão dentro de cada UF | |
|---|---:|
| média entre as 25 UFs | **−0,0064** |
| mínimo / máximo | −0,1514 / +0,2371 |
| UFs com o sinal esperado | **14 de 25** |

Catorze de vinte e cinco é cara ou coroa. E a mediana por escola, que não é dominada por
unidades grandes, já não mostrava gradiente. **O INSE não acrescenta sinal a este alvo**, com
amplitude de 3,3 pontos na prevalência entre quartis — e há uma razão de desenho: o alvo é
relativo à própria UF, e o INSE varia sobretudo *entre* UFs.

Outro resultado contraintuitivo: **o interior evade mais que a capital** (5,67% contra 4,00%),
com INSE praticamente igual.

### 6.3 Estrutura de subgrupo no alvo

O alvo não é homogêneo entre séries. Médias das 27 UFs, rede pública, com os quatro destinos
somando 100%:

| Destino | 1ª série | 2ª série | 3ª série |
|---|---:|---:|---:|
| promoção | 80,8% | **76,3%** | 88,9% |
| repetência | 7,2% | **5,9%** | 3,6% |
| evasão | 9,4% | **14,1%** | 6,5% |
| migração EJA | 2,5% | **3,7%** | 1,0% |

**A 2ª série reprova MENOS que a 1ª e ainda assim perde muito mais aluno.** Na 1ª série a escola
retém o aluno em dificuldade reprovando-o; na 2ª a reprovação cai e a saída salta. Como os
destinos somam 100%, é uma **troca aritmética de retenção por saída**.

- A 2ª série é a de maior saída em **27 de 27 estados**.
- A troca aparece em **25 de 27**; só RN e BA escapam.
- A saída da 2ª série vai de **8,8% no Paraná a 24,2% no Pará**.

Duas explicações candidatas foram testadas e descartadas: a **distorção idade-série** não
explica (correlação média de −0,0161 dentro da UF, com o sinal dividido 14 a 13 entre estados) e
a **migração para EJA** não é fenômeno distintivo da 2ª série (20,8% da saída da 1ª e 20,3% da
2ª — fatia igual).

**Mecanismo, não motivo.** Para onde os alunos vão, os dados respondem. *Por que* o aluno saiu
não está em nenhum arquivo do INEP: o Censo não tem campo de motivo de saída e os microdados
individuais foram suprimidos em 2022. Nada aqui é motivo.

### 6.4 Patologias de modelo encontradas

Três defeitos nos algoritmos originais do projeto, verificáveis nos modelos salvos:

**Falha de granularidade de escore.** A Árvore de Decisão produzia apenas **72 probabilidades
distintas** para 3.873 escolas, e **173 das 200 escolas do topo empatavam no valor de corte** —
a lista de prioridade saía do desempate arbitrário, não do modelo. Isso explica P@200 de 0,3950
com o melhor F1 do conjunto, e é a razão pela qual a seleção por F1 escolhia mal. Os modelos
propostos dão 3.873 escores distintos e **1 empate**.

**Má especificação de distribuição.** O Naive Bayes Gaussiano ajustava média e variância normal
a **18 dos 35 atributos originais, que são binários 0/1** (`in_internet`, `in_biblioteca`,
`rural`). Não é aproximação, é má especificação, e aparece no pior ROC-AUC do conjunto.

**Distância em alta dimensão.** O KNN media distância euclidiana em 35 dimensões, pesando
igualmente percentual de abandono, log de matrícula e flag de quadra de esportes.

### 6.5 Linear contra não-linear como diagnóstico

Em três experimentos consecutivos — troca de algoritmo, INSE e alvo municipal — a **Regressão
Logística liderou ou empatou com o gradient boosting**. Em dados tabulares isso significa que
não havia estrutura de interação sobrando: o sinal era aditivo e já estava extraído.

Com a trajetória, a ordem se inverteu: Floresta (0,6839) e HistGradientBoosting (0,6813) passam
a Logística (0,6769). Os intervalos se sobrepõem, então a inversão é **indício, não resultado
estabelecido** — mas a diferença de P@50, 0,78 contra 0,62, é grande e prática. **A trajetória
trouxe estrutura não-linear que os atributos de retrato não tinham.**

### 6.6 Curvas de aprendizado e ablação — a resposta sobre o teto

Três experimentos com **hiperparâmetros fixos**, escolhidos uma vez, para isolar o efeito do
dado da configuração. Avaliação sempre nos mesmos sete estados reservados, cinco sorteios por
ponto.

**Curva por volume** (Floresta Aleatória, escolas sorteadas dentro dos mesmos 20 estados):

| Escolas no treino | ROC-AUC | Desvio | P@50 |
|---:|---:|---:|---:|
| 729 | 0,6420 | 0,0089 | 0,5840 |
| 1.459 | 0,6634 | 0,0066 | 0,6840 |
| 2.919 | 0,6657 | 0,0067 | 0,6960 |
| 5.109 | 0,6745 | 0,0038 | 0,7440 |
| 7.299 | 0,6804 | 0,0043 | 0,7520 |
| 10.949 | 0,6813 | 0,0023 | 0,7600 |
| **14.599** | **0,6831** | — | 0,7600 |

**Dobrar o treino de 7.299 para 14.599 escolas rendeu +0,0027 de ROC-AUC.** A curva está
saturada.

**Curva por diversidade geográfica** (de 3 a 20 estados sorteados):

| Estados no treino | Escolas médias | ROC-AUC | Desvio | P@50 |
|---:|---:|---:|---:|---:|
| 3 | 2.776 | 0,6452 | 0,0131 | 0,6120 |
| 5 | 3.870 | 0,6721 | 0,0058 | 0,6320 |
| 8 | 5.527 | 0,6649 | 0,0088 | 0,6600 |
| 12 | 8.621 | 0,6777 | 0,0032 | 0,6880 |
| 16 | 10.479 | 0,6794 | 0,0017 | 0,7520 |
| **20** | **14.599** | **0,6839** | — | **0,7800** |

**Ablação cumulativa**, ROC-AUC nos estados reservados:

| Conjunto | Nº | GradBoost | Floresta | Logística | Árvore | KNN | Naive Bayes |
|---|---:|---:|---:|---:|---:|---:|---:|
| rendimento | 8 | 0,5690 | 0,5685 | 0,5720 | 0,5565 | 0,5480 | 0,5587 |
| + distorção | 12 | 0,5889 | 0,5866 | 0,5916 | 0,5728 | 0,5588 | 0,5729 |
| **+ porte** | 17 | 0,6685 | 0,6645 | **0,6747** | 0,6412 | 0,6565 | 0,6243 |
| + infraestrutura | 35 | 0,6738 | 0,6687 | 0,6714 | 0,6383 | 0,6481 | 0,6158 |
| + trajetória | 56 | 0,6813 | **0,6832** | 0,6769 | 0,6443 | 0,6645 | 0,6212 |

| Conjunto | Melhor | ROC-AUC | Ganho sobre o anterior |
|---|---|---:|---:|
| rendimento | Logística | 0,5720 | — |
| + distorção | Logística | 0,5916 | +0,0196 |
| **+ porte** | Logística | **0,6747** | **+0,0831** |
| + infraestrutura | GradBoost | 0,6738 | **−0,0009** |
| + trajetória | Floresta | 0,6832 | +0,0094 |

#### Veredito

| Fonte de ganho | Medida | Ganho em ROC-AUC |
|---|---|---:|
| volume de escolas (total) | 729 → 14.599 | +0,0411 |
| **volume, só o trecho final** | 7.299 → 14.599 | **+0,0027** |
| diversidade geográfica | 3 → 20 estados | +0,0387 |
| **conjunto de atributos** | rendimento → tudo | **+0,1112** |

**A curva satura.** O último dobro de dado rendeu +0,0027, contra +0,1112 vindos dos atributos.
Mais escolas do mesmo tipo **não resolvem**: o teto é **informacional, não amostral**. Isso
transforma o resultado do projeto de "não conseguimos chegar a 0,70" em **"com estes indicadores
não se chega"** — que é uma afirmação mais forte e mais útil.

#### Dois achados que a ablação revelou

**O porte escolar é o grupo de atributos mais importante, com folga: +0,0831** — mais que todos
os outros grupos somados depois dele. Isso **corrige uma conclusão anterior do projeto**, que
havia registrado que "o porte não melhorou a previsão". Aquela conclusão valia para o alvo de
*aumento do abandono* e sob seleção por F1; para o alvo de evasão e sob métricas de ordenação,
matrícula, alunos por turma, alunos por docente e proporção em tempo integral são o que mais
pesa — coerente com `prop_integral` ser o atributo de maior peso do modelo final.

**Os 18 atributos de infraestrutura não contribuem nada: −0,0009.** Internet, biblioteca,
laboratório, quadra, refeitório, água potável, acessibilidade — metade dos atributos de base —
são ruído para este alvo. Isso explica por que o INSE também não ajudou: o que falta não é
descrever melhor o *prédio* ou o *entorno socioeconômico*, e sim o *fluxo de alunos*, que é o
que porte e trajetória medem.

---

## 7 · Aplicação

O modelo não serve para rotular uma escola. Serve para **ordenar uma lista de prioridade de
visita**, e nessa régua o ganho é grande e estatisticamente consistente:

- **P@50 = 0,78** contra prevalência de 0,251 — 3,1 vezes a taxa base
- **P@200 = 0,59** — 2,3 vezes
- Margem sobre o classificador trivial de **+0,0643 [+0,0479; +0,0813]**
- A regra de domínio alternativa (quartil de abandono) tem **ROC-AUC abaixo do acaso**

Para política pública, o achado mais relevante não é o modelo: é que **o indicador de abandono
que o INEP publica, e que está disponível para todo gestor, ordena ao contrário** quando usado
como proxy de evasão. Abandono e evasão são negativamente relacionados em parte por construção
(Spearman −0,24): a coorte esperada conta apenas aprovados e reprovados, então quem abandonou
durante o ano já saiu do denominador.

---

## 8 · Limitações

1. **Uma única transição medida.** Toda a avaliação repousa sobre 2023→2024, a única safra com
   matrícula por série nos dois anos. Nenhum resultado aqui é prova de generalização temporal.
2. **Os estados de teste já foram examinados** em etapas anteriores; não é validação cega
   independente.
3. **O rótulo inclui migração para EJA e transferência entre escolas**, nas proporções medidas
   na seção 6.1. A grandeza é saída do ensino médio regular, não evasão isolada.
4. **Transferência entre municípios** continua entrando como evasão, mesmo na versão municipal.
5. **Todas as correlações são entre escolas, municípios ou estados — nunca entre alunos.** Que a
   distorção idade-série não apareça no nível da escola não autoriza dizer que a idade não
   importa para o aluno: seria falácia ecológica.
6. **Motivo não é respondido** por nenhum dado usado aqui.
7. **O INSE é de 2023 e o INSE anterior é de 2021**; para um ano-base diferente haveria
   defasagem.
8. **A ablação é cumulativa**, então o ganho atribuído a cada grupo depende da ordem de entrada.

## 9 · Trabalhos futuros

1. **Censo Escolar de 2025.** É o único passo que remove a limitação estrutural: com ele a
   transição 2024→2025 vira uma segunda safra medida e permite validação temporal.
2. **Estender a janela da trajetória** além de três anos, já que foi a direção mais produtiva.
3. **Regressão da taxa contínua** no lugar da classificação em quartil, para não descartar a
   informação do alvo num binário.
4. **Geolocalização** via Catálogo de Escolas do INEP cruzada com setor censitário e aglomerado
   subnormal do IBGE, para testar periferia geográfica — a seção 6.2 só conseguiu aproximar com
   capital contra interior.
5. **Levantamento primário na 2ª série**, que é o único caminho para motivo. A lista de 50
   escolas com 78% de acerto serve para escolher onde ir.

Já testados e **sem necessidade de repetir**: troca de algoritmo, INSE, calibração de
probabilidade, separar tempo integral (`prop_integral` é hoje o atributo de maior peso) e alvo
no nível municipal.

---

## Como rodar

| Sistema | O que fazer |
|---|---|
| Windows | dois cliques em `executar.bat` |
| Linux ou macOS | `./executar.sh` |
| Qualquer um | `python executar.py` |

O programa monta o ambiente virtual sozinho na primeira execução, instala as dependências e abre
um menu. Também aceita atalhos:

```bash
python executar.py final       # o modelo final (trajetória)
python executar.py novas       # validação externa, INSE, municipal, trajetória, mecanismo
python executar.py relatorio   # gera resultados/relatorio.html
python executar.py checar      # só o diagnóstico do ambiente
```

Quem nunca usou Python deve seguir o [COMECE_AQUI.md](COMECE_AQUI.md). O plano de trabalho, com
o critério de decisão de cada etapa fixado antes da execução, está no [ROTEIRO.md](ROTEIRO.md).

**Dependências:** numpy, scikit-learn, scipy, matplotlib, joblib, lxml. Nenhuma biblioteca de
modelagem fora do scikit-learn — o gradient boosting é o `HistGradientBoostingClassifier`, não
XGBoost nem LightGBM, de propósito, para que o projeto rode por quem baixa e executa.

### Arquivos de origem

Os CSVs filtrados já estão versionados: **não é preciso baixar nada para treinar**. Duas etapas
precisam de arquivos do INEP em `originais/`, e os scripts imprimem o endereço quando faltam:

| Arquivo | Etapa |
|---|---|
| `tx_transicao_brasil_regioes_ufs_2021_2022.zip` | validação externa, seção 1 |
| `INSE_2023_escolas.xlsx` | confundimento, seção 6.2 |
| `tx_rend_escolas_AAAA.zip`, `TDI_AAAA_ESCOLAS.zip`, `microdados_censo_escolar_AAAA.zip` | reproduzir a extração |

O servidor do INEP **não envia o certificado intermediário** da cadeia TLS, o que faz `curl` e
bibliotecas HTTP recusarem a conexão. O intermediário está em
`http://secure.globalsign.com/cacert/rnpicpedugr46ovtlsca2025.crt` e, anexado ao pacote de
certificados do sistema, resolve o problema **sem desligar a verificação**. O MD5 oficial de cada
pacote é conferido na leitura.

---

## Estrutura

| Arquivo | Função |
|---|---|
| `01_extrair_inep.py` | Extrai taxas de rendimento do INEP |
| `02_analisar_e_treinar.py` | Primeiro experimento, com indicadores de rendimento |
| `03_diagnostico_priorizacao.py` | Analisa a priorização do experimento inicial |
| `04_integrar_tdi.py` | Integra a distorção idade-série por código INEP e ano |
| `05_comparar_modelos_tdi.py` | Compara modelos com e sem distorção |
| `06_integrar_porte.py` | Integra matrículas do Censo, conferindo o MD5 oficial |
| `07_comparar_modelos_porte.py` | Mede o efeito do porte escolar |
| `08_calcular_evasao.py` | Calcula a evasão inter-anual por escola, município e rede |
| `09_validar_evasao.py` | 7 testes do cálculo, por caminho independente |
| `10_modelar_evasao.py` | Primeira previsão de evasão, só Rondônia |
| `11_extrair_nacional.py` | Monta a base nacional, 27 UFs, 100.705 registros |
| `12_evasao_nacional.py` | Calcula a evasão no país inteiro |
| `13_treinar_nacional.py` | Três algoritmos com validação entre estados |
| `14_relatorio.py` | Gera o relatório HTML com gráficos embutidos |
| `15_treinar_ampliado.py` | Seis algoritmos; seleção por PR-AUC (seção 4) |
| `16_validar_externo.py` | Validação contra as taxas oficiais e separação da EJA (seções 1 e 6.1) |
| `17_inse_periferia.py` | INSE 2023 e o teste de confundimento (seção 6.2) |
| `18_evasao_municipal.py` | Rótulo agregado por município (seção 6.1) |
| `19_trajetoria.py` | Atributos de trajetória e o modelo final (seções 2 e 5) |
| `20_mecanismo_series.py` | Estrutura de subgrupo por série nos 27 estados (seção 6.3) |
| `21_curva_ablacao.py` | Curvas de aprendizado e ablação de atributos (seção 6.6) |
| `painel.py` | Painel de acompanhamento no terminal |
| `executar.py` | Ponto de entrada único: ambiente, menu e execução |
| `ROTEIRO.md` | Plano de trabalho, metas e veredito de cada etapa |

Os modelos treinados ficam em `modelos/`, as métricas e relatórios em `resultados/`, os gráficos
em `graficos/` e as bases derivadas em `dados/`. Quatro modelos acima de 5 MB ficam fora do
histórico do Git e se regeneram com semente fixa (`SEED=2026`); está documentado no `.gitignore`.

---

## Fontes

- INEP. Taxas de Rendimento Escolar — Escolas, 2021–2025. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-rendimento-escolar
- INEP. Taxas de Distorção Idade-Série — Escolas, 2021–2024. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-distorcao-idade-serie
- INEP. Microdados do Censo Escolar da Educação Básica, 2021–2024. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-escolar
- INEP. Taxas de Transição Escolar entre Anos Letivos (Indicadores de Fluxo Escolar), 2021/2022. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-transicao
- INEP. Indicador de Nível Socioeconômico (INSE) por escola, 2023. https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/nivel-socioeconomico
- INEP. Indicador de Nível Socioeconômico do Saeb 2021 — Nota Técnica. https://download.inep.gov.br/publicacoes/institucionais/estatisticas_e_indicadores/indicador_nivel_socioeconomico_saeb_2021_nota_tecnica.pdf
- INEP. Dicionário de Indicadores Educacionais — Fórmulas de Cálculo. https://download.inep.gov.br/publicacoes/institucionais/estatisticas_e_indicadores/dicionario_de_indicadores_educacionais_formulas_de_calculo.pdf
