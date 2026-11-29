# Começar a usar

Guia curto para quem vai rodar o projeto pela primeira vez. Não é preciso saber Python.

## 1. Instale o Python

Se o computador ainda não tem, baixe em <https://www.python.org/downloads/>.

No Windows, durante a instalação, marque a caixa **"Add Python to PATH"**. É a única escolha que costuma dar problema se passar batido.

No Linux (Ubuntu ou Debian):

```bash
sudo apt install python3 python3-venv
```

## 2. Baixe o projeto

```bash
git clone https://github.com/P3dr022/Radar_permanecia_Proj-IA.git
cd Radar_permanecia_Proj-IA
```

Quem preferir pode usar o botão **Code → Download ZIP** no GitHub e descompactar.

## 3. Rode

**Windows:** dois cliques em `executar.bat`.

**Linux ou macOS:**

```bash
./executar.sh
```

**Qualquer sistema, pelo terminal:**

```bash
python executar.py
```

Na primeira vez o programa monta sozinho o ambiente e instala as bibliotecas, o que leva um ou dois minutos. Depois aparece um menu:

```
  O que você quer fazer?

    1  Rodar tudo  (precisa de arquivos do INEP)
    2  Calcular a evasão e validar
    3  Treinar os modelos
    4  Gerar o relatório HTML
    5  Montar a base nacional (~3 min)  (precisa de arquivos do INEP)
    7  Treinar com a base nacional (validação entre estados)
    8  Modelo final: trajetória da escola (Etapa 12)
    9  Etapas novas: validação externa, INSE, municipal, trajetória, mecanismo e curvas
    6  Só conferir o ambiente
    0  Sair
```

Digite o número e pressione Enter.

### Qual opção escolher

| Quero… | Opção | Tempo |
|---|---|---|
| só ver se está tudo em ordem | **6** | instantâneo |
| ver os resultados prontos | **4**, e abrir `resultados/relatorio.html` | 1 segundo |
| **treinar o modelo final e ver a IA funcionando** | **8** | ~4 minutos |
| refazer as análises novas (evasão validada, INSE, município, trajetória, séries, curvas) | **9** | ~13 minutos |
| refazer o projeto inteiro do começo | **1** | ~20 minutos |

Quem já sabe o que quer pode pular o menu:

```bash
python executar.py checar      # diagnóstico do ambiente, não escreve nada
python executar.py relatorio   # gera o relatório HTML
python executar.py final       # só o modelo final (Etapa 12)
python executar.py evasao      # calcula a evasão e roda os 7 testes
python executar.py modelos     # treina os modelos das etapas iniciais
python executar.py novas       # as seis etapas novas (A, C, 13, 12, D, E)
python executar.py tudo        # pipeline inteiro
```

## 4. Veja o resultado

A opção 4 grava `resultados/relatorio.html`. Abra o arquivo com dois cliques: ele tem os números, as tabelas e os gráficos embutidos, e funciona em qualquer navegador, sem internet e sem servidor.

No Linux, pelo terminal:

```bash
xdg-open resultados/relatorio.html
```

O relatório está organizado em oito seções, na ordem em que um estudo de aprendizado de máquina deve ser lido: o alvo e como ele é validado, os dados, o modelo, de onde vem o teto de desempenho, três diagnósticos do que limita a previsão, e a aplicação prática.

### Versão em PDF

O repositório já traz `resultados/relatorio.pdf`, com as mesmas 19 páginas em A4, pronto para imprimir ou anexar.

Para regerá-lo, basta ter o WeasyPrint instalado: o `14_relatorio.py` grava o PDF sozinho logo depois do HTML.

```bash
pip install weasyprint
python executar.py relatorio
```

É opcional de propósito — o WeasyPrint **não** está no `requirements.txt`, para não obrigar quem só quer rodar as análises a instalar bibliotecas de renderização. Sem ele, o programa avisa numa linha e segue normalmente, gerando só o HTML.

## Quanto tempo leva, de verdade

Medido numa rodada completa, em um computador comum:

| Etapa | Script | Tempo |
|---|---|---:|
| 9 — evasão no país | `12_evasao_nacional.py` | 1s |
| 10 — treino nacional | `13_treinar_nacional.py` | 1m05 |
| 11 — algoritmos ampliados | `15_treinar_ampliado.py` | 3m26 |
| A — validação externa | `16_validar_externo.py` | 1s |
| C — INSE, periferia e centro | `17_inse_periferia.py` | 6s |
| 13 — evasão municipal | `18_evasao_municipal.py` | 2m47 |
| 12 — trajetória (modelo final) | `19_trajetoria.py` | 4m23 |
| D — mecanismo das séries | `20_mecanismo_series.py` | 1s |
| E — curvas e ablação | `21_curva_ablacao.py` | 5m42 |
| 8 — relatório | `14_relatorio.py` | instantâneo |
| **pipeline inteiro** | | **~20 min** |

O peso está nos quatro treinos, que percorrem 185 configurações de hiperparâmetros cada um.

## Perguntas frequentes

**Preciso baixar os arquivos do INEP?** Não, para rodar as análises. Os dados já processados vêm no repositório. Quatro passos de extração (`01`, `04`, `06` e `11`) precisam dos treze ZIPs nacionais, que somam cerca de 570 MB e não vão para o repositório por tamanho; o programa **avisa e pula** esses passos, e roda todo o resto. O endereço de cada arquivo está no `README.md`.

**Por que o menu diz "precisa de arquivos do INEP" em algumas opções?** Porque elas incluem os passos de extração. Não é erro: o resto roda normalmente.

**Apareceu "Python não foi encontrado".** O Python não está instalado ou não foi adicionado ao PATH. No Windows, reinstale marcando "Add Python to PATH".

**Apareceu erro ao criar o ambiente virtual no Linux.** Falta o pacote de ambientes virtuais: `sudo apt install python3-venv`.

**Posso rodar de novo sem problema?** Pode. Os scripts recalculam tudo e sobrescrevem os resultados. O ambiente só é montado na primeira vez.

**Os resultados mudam a cada rodada?** Não. A semente aleatória é fixa (`SEED=2026`), e uma rodada completa de verificação produziu os 43 modelos, os 43 resultados e os 17 gráficos **byte a byte idênticos** aos versionados. Se você rodar e obtiver números diferentes dos do `README.md`, é sinal de problema, não de variação normal.

**Posso rodar duas vezes ao mesmo tempo, em dois terminais?** Não. Os scripts gravam nos mesmos arquivos de `dados/`, `resultados/` e `modelos/`, e duas rodadas em paralelo se atropelam. Espere a primeira terminar.

## O que dizem os números

Antes de apresentar qualquer resultado, vale ler a seção **Limitações** do `README.md`. Em resumo:

**O que o projeto entrega bem é medição.** A taxa de saída do ensino médio regular foi calculada por coorte, verificada por sete testes internos e **validada contra a fonte oficial do INEP**: a faixa estimada para Rondônia era de 16,5% a 18,6% e o comparável oficial é 18,3%, dentro da faixa. Ao longo do caminho ficaram quantificados dois vieses que qualquer trabalho sobre evasão com dados do INEP precisa tratar: **25,3%** do que se chamava evasão em Rondônia é migração para a EJA, de alunos que seguem estudando, e **29,5%** da perda no nível da escola é transferência para outra escola da mesma cidade.

**A previsão funciona para ordenar, não para rotular.** O modelo final acerta **78% nas 50 escolas de maior escore**, contra 25,1% de uma lista escolhida ao acaso — 3,1 vezes a taxa base. Todos os seis algoritmos superam o chute trivial com intervalo de confiança acima de zero, em sete estados que o modelo nunca viu. Mas o ROC-AUC fica em 0,6839, e a precisão no limiar fica perto da prevalência: **serve para priorizar uma lista de visitas, não para decidir sobre uma escola específica.**

**E o teto foi medido.** As curvas de aprendizado da Etapa E mostram que dobrar o número de escolas rende **+0,0027** de ROC-AUC, enquanto o conjunto de atributos rende **+0,1112**. Ou seja, o limite é da informação disponível nos indicadores públicos, não do tamanho da amostra nem do algoritmo. Mais dados do mesmo tipo não resolvem.

O relatório mostra cada métrica ao lado da referência que ela precisa superar, justamente para que nada disso se perca na apresentação.
