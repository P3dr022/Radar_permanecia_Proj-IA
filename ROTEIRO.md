# Roteiro — da Etapa 10 até o objetivo final

Documento de trabalho. Define o que falta, em que ordem, e qual evidência encerra cada etapa.

## O objetivo final

O projeto não precisa classificar escolas. Precisa **ordenar** escolas, porque o uso real é
entregar à secretaria uma lista de prioridade de visita. Essa diferença decide todo o resto:
a métrica que importa é a precisão no topo da lista, não o F1 no limiar.

Metas, todas medidas em **estados nunca vistos** pelo modelo:

| Critério | Hoje | Meta |
|---|---:|---:|
| Precisão nas 200 primeiras (P@200) | 0,5600 | **≥ 0,65** |
| Precisão nas 50 primeiras (P@50) | 0,6600 | **≥ 0,75** |
| ROC-AUC | 0,6492 | **≥ 0,70** |
| PR-AUC | 0,3927 | **≥ 0,48** |

Mais duas condições que não são números de desempenho e valem tanto quanto:

1. O intervalo de confiança de 95% da diferença contra o **chute trivial** e contra a **regra do
   abandono** inteiramente acima de zero.
2. O relatório final dizendo com clareza para o que o modelo **não** serve. Priorizar lista de
   visita, sim. Rotular uma escola específica ou embasar sanção, não.

A prevalência é fixa em 25,1% por construção do alvo. Então P@200 de 0,65 significa acertar
2,6 vezes mais que o acaso no topo da lista.

## A linha de base (Etapa 10, reproduzida em 2026-11-29)

9.937 escolas de treino em 15 UFs, 4.662 de validação em 5 UFs, 3.873 de teste em 7 UFs
(RO, MT, PE, RS, GO, PB, AM), 35 atributos, 973 positivos reais no teste.

| Modelo | F1 | ROC-AUC | PR-AUC | Precisão | P@50 | P@200 |
|---|---:|---:|---:|---:|---:|---:|
| Árvore | 0,4375 | 0,6381 | 0,3616 | 0,3412 | 0,5600 | 0,3950 |
| KNN | 0,4317 | 0,6492 | 0,3927 | 0,3428 | 0,6600 | 0,5600 |
| Naive Bayes | 0,4156 | 0,6158 | 0,3392 | 0,3289 | 0,3200 | 0,3250 |
| chute trivial | 0,4016 | — | 0,2510 | 0,2510 | — | — |
| regra do abandono | 0,2278 | 0,4711 | — | — | — | — |

**Diagnóstico que a linha de base revelou.** A Árvore ganha em F1 e por isso é anunciada como
melhor modelo, mas no topo da lista faz 0,3950 contra 0,5600 do KNN. O critério de seleção
atual, `(F1, AUC)` em `13_treinar_nacional.py:195`, está escolhendo o modelo errado para o uso
pretendido. Trocar o critério não é ajuste fino: é corrigir um erro de alinhamento entre o que
se otimiza e o que se usa.

---

## Etapa 11 — troca do método de classificação

**Pergunta:** o gargalo é o algoritmo ou o alvo?

### Por que os três métodos atuais não servem

O diagnóstico é verificável nos modelos salvos da Etapa 10, não é opinião:

| Método | Defeito medido |
|---|---|
| Árvore de Decisão | Produz **72 probabilidades distintas** para 3.873 escolas (1,9%). **173 das 200 escolas do topo empatam no valor de corte**, então a lista de prioridade sai do desempate arbitrário, não do modelo. Daí o P@200 de 0,3950 apesar do melhor F1. |
| Naive Bayes Gaussiano | Ajusta média e variância normal a **18 dos 35 atributos, que são binários 0/1** (`in_internet`, `in_biblioteca`, `rural`…). Má especificação, não aproximação. Pior ROC-AUC do conjunto e P@50 de 0,32, abaixo da prevalência. |
| KNN | Mede distância em **35 dimensões**, onde a métrica euclidiana perde poder discriminante, e após padronizar pesa igualmente percentual de abandono, log de matrícula e flag de quadra de esportes. Funciona por acidente: com k=150 e peso por distância, virou estimador de densidade local. |

### O método proposto

**`HistGradientBoostingClassifier`** — gradient boosting com histogramas, o mesmo algoritmo do
LightGBM, já dentro do scikit-learn. Cada razão responde a um defeito acima:

| Problema | Como o boosting resolve |
|---|---|
| 72 escores distintos, 173 empates no corte | Centenas de árvores somadas dão milhares de escores distintos, e ordenação fina |
| 18 binárias tratadas como gaussianas | Árvore não assume distribuição nenhuma |
| Escalas misturadas | Invariante a escala, dispensa padronizar |
| Ausentes achatados pela mediana | Aprende para que lado mandar o ausente em cada nó |
| Interação (escola pequena **e** distorção alta) | Captura por construção |

Fica no scikit-learn em vez de XGBoost ou LightGBM de propósito: **nenhuma dependência nova**
no `requirements.txt`, que é o que mantém o projeto reproduzível por quem baixa e roda.

Acompanham dois modelos com função definida, não como enfeite:

- **Floresta Aleatória** — verificação de robustez. Já estava implementada em `construir()` e
  `grade()` (`13_treinar_nacional.py:128` e `:142`) e tinha ficado fora de `ALGOS` (`:49`).
- **Regressão Logística regularizada** — referência linear interpretável. Num projeto de
  política pública, poder mostrar o coeficiente de cada indicador vale mais que meio ponto de
  AUC. E se o modelo linear empatar com o boosting, não há interação a capturar.

Os três antigos continuam sendo treinados, rotulados como **referência histórica**, para que a
comparação com a Etapa 10 não perca a base.

### Segunda mudança: o critério de seleção

Trocar o ranking de `(F1, AUC)` (`13_treinar_nacional.py:195`) por **PR-AUC**, com **P@200**
como desempate. Partição por UF, alvo, semente e coorte mínima ficam intactos, e o
carregamento é **importado** da Etapa 10 em vez de copiado, para que a comparação seja linha a
linha e não possa divergir por acidente.

**Script:** `15_treinar_ampliado.py`

**Critério de decisão.** Se o melhor ROC-AUC não passar de ~0,66, o gargalo **não** é o
algoritmo e a Etapa 13 deixa de ser opcional. Se passar de 0,68, o caminho é investir em
atributos (Etapa 12) antes de mexer no alvo. O script imprime esse veredito sozinho, para não
depender de leitura otimista.

**Risco:** nenhum relevante. Nada é removido, nada é sobrescrito.

### Resultado (executada em 2026-11-29, 185 configurações, 3m24)

| Modelo | Papel | PR-AUC | ROC-AUC | IC 95% do AUC | P@50 | P@200 | Escores distintos |
|---|---|---:|---:|---|---:|---:|---:|
| GradBoost | proposto | **0,4095** | **0,6721** | [0,6526; 0,6910] | 0,5600 | 0,5200 | 3873 |
| Logística | proposto | 0,4087 | 0,6717 | [0,6523; 0,6912] | 0,6000 | **0,5550** | 3873 |
| Floresta | proposto | 0,4083 | 0,6649 | [0,6461; 0,6842] | 0,6000 | 0,5450 | 3873 |
| KNN | referência | 0,3891 | 0,6478 | [0,6280; 0,6676] | **0,6600** | 0,5450 | 3873 |
| Árvore | referência | 0,3632 | 0,6400 | [0,6201; 0,6595] | 0,5600 | 0,3950 | **55** |
| Naive Bayes | referência | 0,3392 | 0,6158 | [0,5948; 0,6360] | 0,3200 | 0,3250 | 3871 |

**O que melhorou.**

- O defeito de ordenação está corrigido: os três propostos dão 3.873 escores distintos e **1
  empate** no corte do top-200, contra 55 escores e 173 empates da Árvore.
- PR-AUC subiu de 0,3891 para 0,4095 e ROC-AUC de 0,6478 para 0,6721 sobre o melhor da Etapa 10.
- A margem sobre o chute trivial afastou-se de zero: de **+0,0301** [+0,0158; +0,0436] do KNN
  na Etapa 10 para **+0,0480** [+0,0264; +0,0678] da Logística.
- Em **Rondônia**, foco original do projeto, o ROC-AUC subiu de 0,6084 para **0,6910**.
- O Naive Bayes segue sendo o único cujo intervalo inclui zero, ou seja, o único que não supera
  o chute trivial de forma consistente.

**O que não melhorou, e é o que mais importa.**

- **Nenhuma meta foi atingida:** P@200 0,5550 contra 0,65; P@50 0,6000 contra 0,75; ROC-AUC
  0,6717 contra 0,70; PR-AUC 0,4095 contra 0,48.
- **A precisão no topo da lista não subiu.** O KNN da Etapa 10 fazia P@200 de 0,5600 e o melhor
  agora faz 0,5550. No P@50 o KNN continua imbatível, com 0,6600 contra 0,6000 dos propostos.
- O novo critério de seleção, ranqueado por PR-AUC, escolheu para o KNN parâmetros que na
  validação pareciam melhores e no teste deram P@200 de 0,5450, abaixo dos 0,5600 dos
  parâmetros antigos. O critério está mais alinhado ao uso em princípio, mas aqui se ajustou ao
  ruído da validação.
- A queda de validação para teste é sistemática: PR-AUC de ~0,46 para ~0,41, ROC-AUC de ~0,71
  para ~0,67. Os cinco estados de validação são mais fáceis que os sete de teste.
- Desempenho muito desigual entre estados, com a Logística: GO 0,7550 e RS 0,6963 contra
  PE 0,6266.

### O achado que reordena o roteiro

**A Regressão Logística empata com o gradient boosting:** PR-AUC 0,4087 contra 0,4095, ROC-AUC
0,6717 contra 0,6721, e no P@200 ela ganha, 0,5550 contra 0,5200.

Um modelo linear de 35 coeficientes iguala centenas de árvores com boosting. Isso é evidência
direta de que **não há interação nem não-linearidade relevante a capturar nesses atributos**: o
sinal é aditivo e já está extraído. Continuar trocando de algoritmo é desperdício.

**Consequência para a ordem das etapas.** O teto não está no modelo, está no que se dá a ele
para ler e no que se pede que ele preveja. Então a **Etapa 13 (rótulo) passa à frente da
Etapa 12 (atributos)**: não faz sentido acrescentar atributos a um alvo que conta transferência
como evasão. O diagnóstico automático do script ficou em "ganho parcial" por pouco — ROC-AUC de
0,6721 contra o limite de 0,68 — mas o empate da Logística é a evidência mais forte, e ela não
estava prevista no critério.

---

## Etapa A — validação externa e separação da migração para EJA

**Script:** `16_validar_externo.py` · **Executada em 2026-11-29, roda em 1s**

**Pergunta:** o que o projeto mede é de fato evasão, e confere com a fonte oficial?

### A descoberta que motivou a etapa

O INEP **publica taxa de evasão**, nos Indicadores de Fluxo Escolar, e separa quatro destinos
que somam 100%: promoção, repetência, evasão e **migração para EJA**. O cálculo do projeto não
tem a categoria EJA — quem sai do ensino médio regular para a educação de jovens e adultos
desaparece da coorte e entra na conta como evadido.

Rondônia, rede pública, ensino médio, transição 2021/2022 (oficial do INEP):

| | Total | 1ª série | 2ª série | 3ª série |
|---|---:|---:|---:|---:|
| promoção | 79,7% | 78,9% | 72,7% | 90,2% |
| repetência | 4,5% | 6,1% | 4,2% | 2,6% |
| evasão | 11,8% | 11,5% | **16,9%** | 5,4% |
| migração EJA | 4,0% | 3,5% | **6,2%** | 1,8% |

Brasil, rede estadual, para comparar: evasão 9,7% e migração EJA 2,0%. Rondônia está acima da
média nacional em evasão e com **o dobro** da migração para EJA.

**A migração para EJA responde por 25,3% de toda a saída do ensino médio regular em Rondônia.**
Um quarto do que o projeto chama de evasão são alunos que continuam estudando, em outra
modalidade. Não é ajuste fino: é a diferença entre o aluno ter saído da escola e ter mudado de
modalidade.

### A validação externa passou

A coorte do projeto cobre só as transições que chegam às séries 2 e 3 — vem da 1ª e da 2ª — e
**exclui a 3ª**, justamente a de menor evasão. O comparável oficial é, por série, evasão mais
migração para EJA, ponderado pela matrícula de 1ª e 2ª série:

| Componente oficial (RO, 1ª e 2ª série) | 1ª | 2ª | Ponderado |
|---|---:|---:|---:|
| evasão | 11,5% | 16,9% | 13,7% |
| migração EJA | 3,5% | 6,2% | 4,6% |
| **saída do EM regular** | 15,0% | 23,1% | **18,3%** |

A faixa estimada pelo projeto para RO em 2021→2022 é de **16,5% a 18,6%**. O comparável oficial
é **18,3%**, que **cai dentro da faixa**. É a primeira validação externa do projeto, e ela
passa — a reconstrução por frações de série está correta.

O que ela valida, porém, é outra grandeza: **saída do ensino médio regular**, evasão mais
migração para EJA, e não evasão isolada. Os pesos de série de 2021 são aproximados pela
distribuição de 2023 (1ª 59,2%, 2ª 40,8%), porque o Censo não traz matrícula por série em 2021.

### Quais séries — respondido, com os dados do próprio projeto

A fórmula da Etapa 9 separa em dois sem sobra, porque cada parcela da coorte tem destino certo:

```
esperado_2a(t+1) = m1(t)·a1(t) + m2(t)·r2(t)     observado_2a = m2(t+1)
esperado_3a(t+1) = m2(t)·a2(t) + m3(t)·r3(t)     observado_3a = m3(t+1)
```

Decomposição da transição 2023→2024, em 18.668 escolas:

| Transição | Coorte esperada | Observada | Evasão |
|---|---:|---:|---:|
| 1ª → 2ª série | 2.222.914 | 2.128.170 | 4,26% |
| 2ª → 3ª série | 1.955.749 | 1.861.902 | **4,80%** |
| Rondônia, 1ª → 2ª | | | 6,91% |
| Rondônia, 2ª → 3ª | | | **9,32%** |

**O padrão concorda com o oficial:** a segunda série é o gargalo nos dois. São anos diferentes,
então isto é comparação de padrão, não validação.

### Limites descobertos

- As taxas oficiais vão até **2021/2022**. O número principal do projeto, 2023→2024, **não tem
  contraparte oficial publicada**.
- **Não existe arquivo oficial por escola** — só Brasil, região, UF e município. Validação
  externa por escola é impossível, e sempre será agregada.
- O arquivo por UF separa Total, Pública e Privada, **não Estadual**. Para Rondônia a leitura
  usa "Pública", que no ensino médio é quase toda estadual.
- O arquivo **por município** veio junto (16 MB) e é exatamente a unidade que a Etapa 13 pede.

### Saídas

`dados/taxas_transicao_oficiais_em_2021_2022.csv` (183 linhas, versionável) ·
`dados/evasao_por_serie_nacional.csv.gz` (18.668 escolas) ·
`resultados/etapa_a_validacao_externa.json` · `resultados/etapa_a_evasao_por_serie_uf.csv` ·
`graficos/etapa_a_validacao_externa.png`

Os ZIPs ficam em `originais/`, que o `.gitignore` já exclui. O MD5 oficial de cada planilha é
conferido na leitura. O servidor do INEP não envia o certificado intermediário da cadeia TLS: o
intermediário está em `http://secure.globalsign.com/cacert/rnpicpedugr46ovtlsca2025.crt` e,
anexado ao pacote de certificados, resolve sem desligar a verificação.

---

## Etapa C — periferia e centro: o nível socioeconômico da escola

**Script:** `17_inse_periferia.py` · **Executada em 2026-11-29, roda em 7s**

**Pergunta:** periferia evade mais que centro, e isso ajuda o modelo?

### A fonte

O INEP publica o **Indicador de Nível Socioeconômico (INSE) por escola**, construído de itens
sobre escolaridade dos pais, bens do domicílio e infraestrutura da casa do aluno. A edição
**2023** cobre 69.756 escolas e coincide com o ano-base do modelo, **sem defasagem**. Três eixos:
`MEDIA_INSE` em 8 níveis, `TP_CAPITAL` (capital ou interior) e `TP_LOCALIZACAO` (urbana/rural).

**Cobertura: 98,4%** — 18.179 das 18.472 escolas com evasão medida. E não é enviesada: as 293
sem INSE têm evasão de 5,73% contra 5,34% das que têm.

### O resultado aparente, que é uma armadilha

| Quartil de INSE | Faixa | Escolas | Evasão agregada | Mediana por escola |
|---|---|---:|---:|---:|
| Q1 (menor INSE) | 2,46 a 4,45 | 4.545 | **7,15%** | 6,99% |
| Q2 | 4,46 a 4,96 | 4.476 | 7,25% | 8,17% |
| Q3 | 4,97 a 5,27 | 4.562 | 3,98% | 7,94% |
| Q4 (maior INSE) | 5,28 a 6,53 | 4.596 | **3,10%** | 6,67% |

Lido de fora, isso diz que escola pobre evade 2,31 vezes mais. **É falso**, e três coisas na
própria tabela já avisam: a mediana por escola não tem gradiente nenhum, o Spearman nacional é
de −0,0096 (p = 0,20) e a prevalência do alvo do modelo é plana.

### A prova do confundimento

**O INSE é quase um rótulo de estado:**

| UF | INSE médio | Evasão agregada | Quartil dominante |
|---|---:|---:|---|
| PI | 4,13 | +8,54% | Q1 (87%) |
| BA | 4,26 | +10,76% | Q1 (79%) |
| SP | 5,26 | −1,21% | Q4 (47%) |
| SC | 5,49 | +5,17% | Q4 (86%) |

Pará tem 71,7% das escolas no Q1 e 0,2% no Q4; Santa Catarina tem 85,6% no Q4 e 0,1% no Q1. E
as UFs diferem enormemente em evasão por política de rede. O gradiente nacional é **composição**.

**Dentro do mesmo estado a relação desaparece e troca de sinal:**

| Spearman INSE × evasão dentro de cada UF | |
|---|---:|
| média entre as UFs | **−0,0064** |
| mínimo (MT) | −0,1514 |
| máximo (RR) | +0,2371 |
| UFs com sinal negativo | 14 de 25 |

Catorze de vinte e cinco é cara ou coroa. E a evasão por quartil dentro das UFs grandes não é
monotônica: RJ faz 7,79% / 6,33% / 6,84% / 8,18%, um U; MG faz 4,35% / 6,31% / 5,45% / 3,47%.

### Capital contra interior contradiz a intuição

| | Escolas | Evasão agregada | INSE médio |
|---|---:|---:|---:|
| Capital | 2.568 | **4,00%** | 4,912 |
| Interior | 15.611 | **5,67%** | 4,870 |
| Urbana | 16.164 | 5,31% | 4,927 |
| Rural | 2.015 | 5,80% | 4,461 |

**O interior evade mais que a capital**, com INSE praticamente igual. O eixo geográfico que
pesa não é centro contra periferia: é capital contra interior, e na direção oposta à esperada.

### Sinal para o modelo: não há

| Quartil de INSE | Prevalência do alvo |
|---|---:|
| Q1 | 23,6% |
| Q2 | 26,5% |
| Q3 | 26,7% |
| Q4 | 23,4% |

Amplitude de **3,3 pontos** sobre uma prevalência de 25,1%, e não monotônica. **O INSE não vai
romper o teto da Etapa 11.**

### A tensão de desenho que isto revela

O alvo do projeto é "estar no quartil superior de evasão **dentro da própria UF**", escolhido na
Etapa 10 para neutralizar diferenças de política entre redes — sem isso o modelo aprenderia a
distinguir São Paulo de Mato Grosso. Mas essa mesma escolha **remove por construção a variação
que o INSE carrega**, porque o INSE varia sobretudo *entre* estados, não dentro deles.

Ou seja: não é que o nível socioeconômico não importe para evasão. É que, no desenho atual, ele
não *pode* importar. Para o INSE ter chance de pesar, a comparação precisaria ser entre escolas
da mesma cidade ou região, não do mesmo estado — o que aponta para a **Etapa 13**.

### O que esta etapa não responde

Capital contra interior **não é** centro contra periferia dentro da cidade. Uma escola de INSE
baixo numa capital é quase certo periférica, e a combinação dos dois eixos aproxima, mas
delimitar periferia geográfica exigiria a coordenada da escola cruzada com setor censitário e
aglomerado subnormal do IBGE. O campo de latitude e longitude existe no Censo mas está
desabilitado para entrada desde 2018; o Catálogo de Escolas do INEP exporta coordenadas.

### Saídas

`dados/inse_escolas_2023.csv` (18.179 escolas, 2,0 MB) · `resultados/etapa_c_inse.json` ·
`resultados/etapa_c_inse_por_quartil.csv` · `graficos/etapa_c_inse_periferia.png`

O `.gitignore` passou a excluir também `originais/*.xlsx` e `originais/*.ods`, porque o INSE tem
8,8 MB.

---

## Etapa 12 — a trajetória da escola

**Pergunta:** quatro anos de história pesam mais que um retrato?

**O que muda**

A base `dados/nacional_integrado.csv.gz` tem 2021, 2022, 2023, 2024 e 2025, cerca de 20 mil
escolas por ano, 100.705 registros. O `carregar()` da Etapa 10 lê **apenas a linha do
`ano_base`** e descarta o resto. Quatro anos de trajetória por escola estão na base, intocados.

- Variação e tendência de abandono, reprovação, distorção e matrícula entre 2021 e 2024.
- Quantos anos a escola aparece na base, que distingue escola estável de escola intermitente.
- **Calibração de probabilidade** com `CalibratedClassifierCV`. Hoje o limiar é escolhido na
  validação e aplicado a um modelo **re-treinado em treino+validação**: as duas escalas de
  probabilidade não coincidem e o limiar chega torto ao teste.
- Atributos de contexto já presentes na base e ignorados: `cod_municipio`, `regiao`,
  `dependencia` e a razão entre matrícula de Ensino Médio e matrícula da educação básica.

**Script:** `19_trajetoria.py` · **Executada em 2026-11-29, roda em ~5min**

**Critério de decisão, fixado ANTES da execução.** ROC-AUC ≥ 0,72: a trajetória era o que
faltava. Entre 0,68 e 0,72: ganho real mas insuficiente. Abaixo de 0,68: quarto ataque falhou.

**Risco tratado:** a janela para em 2023, porque o alvo é a transição 2023→2024. Usar 2024 ou
2025 em qualquer atributo vazaria o alvo.

### Resultado: o maior ganho do projeto

21 atributos de trajetória sobre os 35 de base, total de 56. Para cada um de seis indicadores
(abandono, reprovação, distorção total e abandono por série), três resumos: variação do último
ano, tendência por mínimos quadrados e volatilidade. Mais variação e tendência do log da
matrícula, e o número de anos presentes. 99,4% das escolas têm tendência calculável, com média
de 2,98 anos presentes.

| Modelo | Papel | PR-AUC | ROC-AUC | IC 95% do AUC | P@50 | P@200 | Etapa 11 | Ganho |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **Floresta** | proposto | **0,4331** | **0,6839** | [0,6650; 0,7031] | **0,7800** | 0,5750 | 0,6649 | **+0,0190** |
| GradBoost | proposto | 0,4252 | 0,6813 | [0,6618; 0,7003] | 0,6000 | **0,5900** | 0,6721 | +0,0092 |
| Logística | proposto | 0,4178 | 0,6769 | [0,6579; 0,6962] | 0,6200 | 0,5350 | 0,6717 | +0,0052 |
| KNN | referência | 0,4125 | 0,6645 | [0,6451; 0,6836] | 0,6400 | 0,5750 | 0,6478 | +0,0167 |
| Árvore | referência | 0,3796 | 0,6443 | [0,6238; 0,6658] | 0,6400 | 0,5250 | 0,6400 | +0,0043 |
| Naive Bayes | referência | 0,3320 | 0,6212 | [0,6009; 0,6408] | 0,4000 | 0,3550 | 0,6158 | +0,0054 |

**Os seis modelos melhoraram.** Nenhum piorou.

### A primeira meta atingida em todo o projeto

| Meta | Alvo | Obtido | |
|---|---:|---:|:--|
| P@50 | 0,75 | **0,7800** | **sim** |
| P@200 | 0,65 | 0,5750 | não |
| ROC-AUC | 0,70 | 0,6839 | não |
| PR-AUC | 0,48 | 0,4336 | não |

Nas 50 escolas de maior escore, **39 estão de fato no quartil crítico**, contra uma prevalência
de 25,1%. É **3,1 vezes** a taxa base, e é o número que importa para entregar uma lista de visita.

### Mais dois avanços de rigor

**Todos os seis modelos agora superam o chute trivial com intervalo acima de zero.** Na Etapa 11
eram cinco de seis — o Naive Bayes falhava. A margem da Floresta, **+0,0643 [+0,0479; +0,0813]**,
é a maior do projeto (a melhor da Etapa 11 era +0,0480).

**O modelo linear deixou de liderar.** Nas Etapas 11, C e 13 a Logística liderava ou empatava, e
eu usei isso para argumentar que não havia estrutura de interação a capturar. Com a trajetória,
Floresta (0,6839) e GradBoost (0,6813) passam a Logística (0,6769). Os intervalos se sobrepõem,
então a inversão é indício e não resultado estabelecido — mas a diferença de P@50, 0,78 contra
0,62, é grande e prática.

### O que de fato pesou

| Atributo | Peso | Origem |
|---|---:|---|
| prop_integral | 0,1594 | base |
| log_matriculas | 0,0688 | base |
| **tend_log_matriculas** | 0,0679 | **trajetória** |
| alunos_por_docente | 0,0522 | base |
| log_matriculas_bas | 0,0469 | base |
| alunos_por_turma | 0,0339 | base |
| **var_log_matriculas** | 0,0312 | **trajetória** |
| distorcao_em | 0,0250 | base |
| distorcao_1a | 0,0231 | base |
| **vol_reprovacao_em** | 0,0219 | **trajetória** |
| distorcao_2a | 0,0208 | base |
| **vol_distorcao_em** | 0,0207 | **trajetória** |

Quatro dos doze vêm da trajetória, e o que elas medem é coerente: **a escola está encolhendo ou
crescendo** (tendência e variação da matrícula) e **o quanto ela oscila** (volatilidade da
reprovação e da distorção). A hipótese da volatilidade vinha da Etapa 4, que encontrou escolas
pequenas oscilando 5,98 p.p. no abandono sem que o porte rendesse previsão. A oscilação em si
rendeu; o porte apenas a sinalizava de forma indireta.

### A calibração não ajudou

| Floresta | PR-AUC | ROC-AUC | P@50 | P@200 | F1 |
|---|---:|---:|---:|---:|---:|
| sem calibração | 0,4331 | **0,6839** | **0,7800** | 0,5750 | 0,4659 |
| com calibração isotônica | 0,4336 | 0,6826 | 0,7400 | 0,5750 | 0,4542 |

Praticamente igual, levemente pior no topo da lista. O desalinhamento entre a escala de
probabilidade da validação e a do modelo re-treinado existe, mas corrigi-lo com isotônica não
melhora o que importa. Negativo honesto.

### Correção de uma conclusão anterior

Ao fim da Etapa 13 eu escrevi que "o limite é a informação disponível nos registros
administrativos do INEP, não o método", e que continuar mexendo era desperdício. **Estava
errado, e cedo demais.** Havia informação não usada dentro do próprio repositório, e ela rendeu
o maior ganho isolado do projeto. A conclusão correta é mais modesta: o teto de ROC-AUC 0,70 não
foi rompido, mas não está provado que seja intransponível.

---

## Etapa 13 — um alvo sem o ruído da transferência

**Pergunta:** o teto é do modelo ou do rótulo?

**O que muda**

Os próprios cuidados registrados em `resultados/etapa10_nacional.json` admitem:
*"transferência entre escolas continua entrando como evasão no nível da escola"*. O aluno que
muda de escola na mesma cidade aparece como evadido. Isso é ruído direto no rótulo, e **nenhum
algoritmo supera rótulo errado**.

A saída é mudar a unidade de análise para o **município**: agregar a coorte esperada e a
observada de todas as escolas da cidade antes de dividir. Quem troca de escola dentro do
município deixa de contar como evasão.

**Script:** `17_evasao_municipal.py`

**Custo, que é real.** O n cai de ~18,5 mil escolas para ~5 mil municípios, e a pergunta muda
de "qual escola visitar" para "qual rede municipal priorizar". Isso é decisão de pesquisa dos
três autores, não escolha técnica minha.

**Executar apenas se** a Etapa 11 mostrar que o algoritmo não é o gargalo. Caso contrário, esta
etapa troca uma pergunta boa por uma pergunta diferente sem necessidade.

---

## Etapa 13 — evasão municipal: um rótulo sem transferência interna

**Script:** `18_evasao_municipal.py` · **Executada em 2026-11-29, roda em ~3min**

### O ganho de medição: 29,5% da "evasão" era transferência

Somar a coorte esperada e a observada de todas as escolas do município antes de dividir faz a
transferência interna se cancelar — a escola que perdeu tem observado abaixo do esperado, a que
recebeu tem acima, e na soma os dois se anulam.

| Perda de alunos | Total | Leitura |
|---|---:|---|
| somando só escolas que perderam | 352.857 | o que o nível da escola chama de evasão |
| somando só municípios que perderam | 248.885 | o que sobra depois do cancelamento |
| **cancelado pela agregação** | **103.972** | **29,5% era transferência interna** |

Quase um terço. A taxa nacional não muda (4,51%), porque as somas de esperado e observado são as
mesmas; o que muda é o **rótulo de cada unidade**, e é o rótulo que o modelo aprende.

**Viés descoberto no filtro da Etapa 10.** Descartar escolas que terminam com mais de 1,5× a
coorte esperada remove justamente as unidades de evasão negativa, e por isso **infla** a taxa
nacional de 4,51% para 5,34%. Aqui as escolas não são filtradas antes de agregar — seria
destruir o cancelamento — e o descarte por absorção é aplicado no município, onde o que sobra é
transferência entre cidades (9 municípios descartados).

### Desenho

5.529 municípios com coorte ≥ 20. A mediana é de **1 escola por município** (52,9% têm só uma),
mas os demais concentram 84,7% das escolas, então a correção alcança a maior parte da rede.

Quartil dentro do município é inviável (só 20% têm 4 ou mais escolas), então o alvo segue
relativo à UF, agora **entre municípios** — o que move a comparação para dentro do estado, entre
cidades, que era a condição que a Etapa C apontou como necessária para o INSE ter chance.
Prevalência 25,2%. Partição por UF e algoritmos importados das Etapas 10 e 11. 40 atributos.

### O resultado: limpar o rótulo não melhorou a previsão

| Modelo | Papel | PR-AUC | ROC-AUC | IC 95% do AUC | P@50 | P@200 | ROC-AUC Etapa 11 |
|---|---|---:|---:|---|---:|---:|---:|
| Logística | proposto | **0,3812** | **0,6383** | [0,6036; 0,6736] | 0,5200 | 0,4650 | 0,6717 |
| KNN | referência | 0,3614 | 0,6190 | [0,5845; 0,6546] | 0,4200 | 0,4000 | 0,6478 |
| GradBoost | proposto | 0,3528 | 0,6182 | [0,5845; 0,6522] | 0,4600 | 0,3950 | 0,6721 |
| Floresta | proposto | 0,3550 | 0,6131 | [0,5794; 0,6489] | 0,4400 | 0,3800 | 0,6649 |
| Naive Bayes | referência | 0,3160 | 0,5890 | [0,5548; 0,6248] | 0,3000 | 0,3750 | 0,6158 |
| Árvore | referência | 0,3171 | 0,5833 | [0,5504; 0,6183] | 0,4600 | 0,3650 | 0,6400 |

O melhor ROC-AUC caiu de 0,6721 (escola) para 0,6383 (município), **−0,0338**. Os intervalos se
sobrepõem, então o correto é dizer **"não melhorou"**, não "piorou de forma estabelecida".

**O rigor estatístico enfraqueceu.** Na Etapa 11, cinco dos seis modelos superavam o chute
trivial com intervalo acima de zero. Aqui, **só o GradBoost** (+0,0244 [+0,0026; +0,0459]). As
unidades caíram de 3.873 para 1.387 e os intervalos alargaram, como previsto.

**Desempenho muito desigual entre estados** (Logística): AM 0,7745 e PE 0,7536 contra RS 0,5852 e
MT 0,5935. Mas AM tem só 62 municípios no teste, então a variação é em boa parte tamanho de
amostra.

### O INSE continua sem sinal, mesmo na nova unidade

| Quartil de INSE (municípios) | Municípios | Evasão agregada | Prevalência do alvo |
|---|---:|---:|---:|
| Q1 | 1.348 | +6,35% | 26,0% |
| Q2 | 1.395 | +6,92% | 23,9% |
| Q3 | 1.380 | +2,81% | **28,9%** |
| Q4 | 1.376 | +2,79% | 21,4% |

A amplitude é de 7,5 pontos, mas a sequência **não é monotônica** — o 3º quartil é o mais alto —
e o Spearman dentro da UF entre municípios é de −0,0228, contra −0,0064 entre escolas. É
variação sem direção, não gradiente. Mudar a unidade não ressuscitou o INSE.

### A conclusão que as três etapas juntas sustentam

Três ataques independentes ao mesmo teto:

| Ataque | Etapa | Resultado |
|---|---|---|
| trocar o algoritmo | 11 | ROC-AUC 0,6478 → 0,6721 (+0,024) |
| acrescentar informação nova (INSE) | C | sem sinal; gradiente era composição por estado |
| limpar o rótulo (município) | 13 | ROC-AUC 0,6721 → 0,6383 (não melhorou) |

Nenhum rompeu a faixa de 0,64 a 0,67. E a **Regressão Logística lidera ou empata nas três**, o
que em dados tabulares significa que não há estrutura de interação sobrando.

**O limite é a informação disponível nos registros administrativos do INEP, não o método.** Essa
é uma conclusão negativa, mas é um resultado: economiza o esforço de quem fosse tentar o próximo
algoritmo, e redireciona a pergunta do projeto da previsão para a medição, que é onde ele
entrega resultado forte (Etapa A: validação externa aprovada; Etapa 13: 29,5% de transferência
quantificada).

### Saídas

`dados/evasao_municipal.csv` (5.529 municípios) · `resultados/etapa13_municipal.json` ·
`resultados/etapa13_metricas.csv` · `graficos/etapa13_municipal.png` ·
`modelos/Etapa13_*_municipal.joblib`

---

## Etapa D — o mecanismo da 2ª série, comparado nos 27 estados

**Script:** `20_mecanismo_series.py` · **Executada em 2026-11-29, roda em 1s**

**Pergunta:** dá para definir os *motivos* da evasão? Exemplo: o 2º ano.

### A distinção que organiza a etapa

| | Os dados respondem? |
|---|---|
| **Mecanismo** — para onde os alunos vão | **Sim.** Os quatro destinos do INEP somam 100%: é contabilidade fechada, não amostra |
| **Explicação** — candidatas testáveis, como a distorção idade-série | **Sim, para descartar** |
| **Motivo** — por que o aluno saiu | **Não.** O Censo não tem campo de motivo e os microdados individuais foram suprimidos em 2022 |

Nada nesta etapa é motivo.

### O achado: a 2ª série troca retenção por saída

Médias das 27 UFs, rede pública, oficial do INEP 2021/2022:

| Destino | 1ª série | 2ª série | 3ª série |
|---|---:|---:|---:|
| promoção | 80,8% | **76,3%** | 88,9% |
| repetência | 7,2% | **5,9%** | 3,6% |
| evasão | 9,4% | **14,1%** | 6,5% |
| migração EJA | 2,5% | **3,7%** | 1,0% |

**A 2ª série reprova MENOS que a 1ª e ainda assim perde muito mais aluno.** Na 1ª a escola
segura o aluno em dificuldade reprovando-o; na 2ª a reprovação cai e a saída salta. Como os
quatro destinos somam 100%, é uma troca aritmética, não coincidência de dois indicadores.

| O padrão aparece em quantos estados | |
|---|---:|
| a 2ª série é a de maior saída | **27 de 27** |
| a 2ª reprova menos **E** perde mais que a 1ª | **25 de 27** |
| a coorte do projeto também aponta a 2ª (2023→2024) | 13 de 27 |

Só RN e BA quebram a troca. A saída da 2ª série vai de **8,8% no Paraná a 24,2% no Pará**.

| Região | UFs | saída 1ª | saída 2ª | saída 3ª | com a troca |
|---|---:|---:|---:|---:|---:|
| Norte | 7 | 13,6% | **19,4%** | 9,1% | 7 de 7 |
| Nordeste | 9 | 11,3% | 18,2% | 6,7% | 7 de 9 |
| Centro-Oeste | 4 | 13,3% | 17,8% | 7,7% | 4 de 4 |
| Sudeste | 4 | 11,0% | 16,4% | 5,1% | 4 de 4 |
| Sul | 3 | 9,7% | 14,5% | 9,0% | 3 de 3 |

### A concordância fraca por UF, e por que não invalida nada

A coorte do projeto aponta a 2ª série em apenas **13 de 27** UFs, contra 27 de 27 na fonte
oficial. **As duas medidas não têm o mesmo denominador:** a oficial mede a perda entre quem
*estava* na série; a do projeto, entre quem *deveria chegar* à série seguinte — aprovado da
anterior mais repetente da própria. Somem-se anos diferentes (2021/2022 contra 2023→2024). No
agregado nacional as duas concordam (4,26% contra 4,80%); por UF, não. Nenhuma deve ser
apresentada como confirmação da outra nesse nível.

### Duas explicações candidatas, descartadas

**A distorção idade-série não explica.** Correlação dentro de cada UF, entre escolas:

| | Média | Mínimo | Máximo | UFs com o sinal esperado |
|---|---:|---:|---:|---:|
| distorção 1ª × evasão 1ª→2ª | −0,0050 | −0,3519 | +0,2514 | 15 de 27 |
| distorção 2ª × evasão 2ª→3ª | −0,0161 | −0,2998 | +0,2690 | 14 de 27 |

Cara ou coroa. **Ressalva ecológica:** é correlação entre escolas, não entre alunos. No nível do
aluno o efeito pode existir e a agregação escondê-lo; dizer que a idade não importa seria a
mesma falácia, ao contrário.

**A migração para EJA não é história da 2ª série.** Da saída total, a EJA responde por 20,8% na
1ª e 20,3% na 2ª — fatia praticamente igual. "Vão trabalhar e migram para a EJA no 2º ano" não
se sustenta como explicação distintiva: a 2ª perde mais no total, não mais *para a EJA*.

### O que isto vale

Vale como **direcionamento de pesquisa**. Quem for responder motivo — questionário, entrevista,
busca ativa — agora sabe que o lugar é a 2ª série, em 27 de 27 estados, e que a pergunta certa
não é "por que o aluno é reprovado" mas **"por que ele não é nem reprovado nem promovido, e
simplesmente sai"**. A lista de 50 escolas da Etapa 12, com 78% de acerto, serve para escolher
onde ir.

A leitura de que a 2ª série é "o meio do caminho, sem linha de chegada à vista e sem o colchão
da retenção" é **interpretação, não resultado**.

### Saídas

`dados/mecanismo_series_uf.csv` (27 UFs) · `resultados/etapa_d_mecanismo.json` ·
`graficos/etapa_d_mecanismo_series.png`

---

## Etapa E — curvas de aprendizado e ablação: falta dado ou falta sinal?

**Script:** `21_curva_ablacao.py` · **Executada em 2026-11-29, roda em ~6min**

**Pergunta:** o teto vem de falta de volume, de falta de diversidade de redes, ou de falta de
sinal nos atributos? Até aqui as três hipóteses estavam misturadas.

**Método:** hiperparâmetros **fixos** nos três experimentos, escolhidos uma vez, para isolar o
efeito do dado da configuração. Cinco sorteios por ponto. Avaliação sempre nos mesmos sete
estados reservados.

### Curva por volume (Floresta, escolas sorteadas dentro dos mesmos 20 estados)

| Escolas | ROC-AUC | Desvio | P@50 |
|---:|---:|---:|---:|
| 729 | 0,6420 | 0,0089 | 0,5840 |
| 1.459 | 0,6634 | 0,0066 | 0,6840 |
| 2.919 | 0,6657 | 0,0067 | 0,6960 |
| 5.109 | 0,6745 | 0,0038 | 0,7440 |
| 7.299 | 0,6804 | 0,0043 | 0,7520 |
| 10.949 | 0,6813 | 0,0023 | 0,7600 |
| **14.599** | **0,6831** | — | 0,7600 |

**Dobrar o treino de 7.299 para 14.599 escolas rendeu +0,0027.** Saturada.

### Curva por diversidade geográfica

| Estados | Escolas médias | ROC-AUC | Desvio | P@50 |
|---:|---:|---:|---:|---:|
| 3 | 2.776 | 0,6452 | 0,0131 | 0,6120 |
| 5 | 3.870 | 0,6721 | 0,0058 | 0,6320 |
| 8 | 5.527 | 0,6649 | 0,0088 | 0,6600 |
| 12 | 8.621 | 0,6777 | 0,0032 | 0,6880 |
| 16 | 10.479 | 0,6794 | 0,0017 | 0,7520 |
| **20** | **14.599** | **0,6839** | — | **0,7800** |

O P@50 sobe muito mais que o ROC-AUC com a diversidade: de 0,6120 com 3 estados para 0,7800 com
20. **Variedade de redes melhora sobretudo o topo da lista**, que é o que o uso exige.

### Ablação cumulativa

| Conjunto | Nº | GradBoost | Floresta | Logística | Árvore | KNN | Naive Bayes |
|---|---:|---:|---:|---:|---:|---:|---:|
| rendimento | 8 | 0,5690 | 0,5685 | 0,5720 | 0,5565 | 0,5480 | 0,5587 |
| + distorção | 12 | 0,5889 | 0,5866 | 0,5916 | 0,5728 | 0,5588 | 0,5729 |
| **+ porte** | 17 | 0,6685 | 0,6645 | **0,6747** | 0,6412 | 0,6565 | 0,6243 |
| + infraestrutura | 35 | 0,6738 | 0,6687 | 0,6714 | 0,6383 | 0,6481 | 0,6158 |
| + trajetória | 56 | 0,6813 | **0,6832** | 0,6769 | 0,6443 | 0,6645 | 0,6212 |

Ganhos do melhor de cada conjunto: distorção **+0,0196**, porte **+0,0831**, infraestrutura
**−0,0009**, trajetória **+0,0094**.

### Veredito

| Fonte de ganho | Medida | Ganho em ROC-AUC |
|---|---|---:|
| volume de escolas (total) | 729 → 14.599 | +0,0411 |
| **volume, trecho final** | 7.299 → 14.599 | **+0,0027** |
| diversidade geográfica | 3 → 20 estados | +0,0387 |
| **conjunto de atributos** | rendimento → tudo | **+0,1112** |

**O teto é informacional, não amostral.** Isso converte o resultado do projeto de "não
conseguimos chegar a 0,70" em **"com estes indicadores não se chega"** — afirmação mais forte,
e sustentada por experimento em vez de impressão.

### Dois achados que corrigem leituras anteriores

**O porte é o grupo mais importante, com folga (+0,0831)** — mais que todos os grupos que vêm
depois dele somados. Isso corrige a conclusão da Etapa 4, que registrou que "o porte não
melhorou a previsão": aquilo valia para o alvo de *aumento do abandono* e sob seleção por F1.
Para o alvo de evasão e sob métricas de ordenação, matrícula, alunos por turma, alunos por
docente e proporção em tempo integral são o que mais pesa — coerente com `prop_integral` ser o
atributo de maior peso do modelo final.

**Os 18 atributos de infraestrutura não contribuem nada (−0,0009).** Metade dos atributos de
base é ruído para este alvo. Isso explica por que o INSE também falhou: o que falta não é
descrever melhor o prédio nem o entorno socioeconômico, e sim o **fluxo de alunos**, que é o que
porte e trajetória medem.

### Saídas

`resultados/etapa_e_curva_ablacao.json` · `resultados/etapa_e_ablacao.csv` ·
`resultados/etapa_e_curvas.csv` · `graficos/etapa_e_curva_ablacao.png`

---

## Etapa 14 — consolidação

- Atualizar `14_relatorio.py` para mostrar **P@50 e P@200 ao lado da prevalência**, que é a
  referência honesta para uso em priorização, em vez de apresentar a precisão global no limiar
  como veredito.
- Atualizar o README com o resultado final e com os limites.
- Registrar no relatório que a avaliação usa **uma única transição**, 2023→2024, a única com
  matrícula por série nos dois anos.

---

## O teto que nenhuma etapa remove

A avaliação depende de uma só safra. A transição 2024→2025 exige o Censo Escolar de 2025, que o
INEP ainda não publicou. Com uma única transição medida, o intervalo de confiança não encolhe
por mais esperto que o modelo fique, e nenhum resultado aqui deve ser apresentado como prova de
generalização temporal. Vale para escolhas de política pública: serve para priorizar listas,
não para rotular escolas.
