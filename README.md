# Do contorno ao batimento: segmentação do ventrículo esquerdo em vídeos de ecocardiograma

## Resumo

Este trabalho treina do zero uma U-Net com codificador ResNet50 para segmentar o ventrículo esquerdo em vídeos de ecocardiograma do EchoNet-Dynamic. No teste, o modelo atingiu Dice de 0,924, com erros concentrados na sístole. Segmentando todos os quadros, a área do ventrículo vira uma curva em que cada batimento pode ser medido, e a FE de cada batimento é estimada sem nenhum treino extra, com erro médio de 7,3 pontos em relação ao especialista.

## 1. Introdução

O ecocardiograma é um exame de ultrassom do coração gravado em vídeo. Uma das medidas mais usadas nele é a **fração de ejeção (FE)** do ventrículo esquerdo, a câmara que bombeia o sangue para o corpo: a FE diz que fração do sangue o ventrículo empurra a cada batida. Para calculá-la, o especialista marca o ventrículo em dois momentos do ciclo cardíaco: cheio (**diástole**) e contraído (**sístole**).

Essa avaliação manual olha poucos batimentos e varia bastante entre avaliadores, mesmo com anos de treinamento (Ouyang et al., 2020). Em 2020, a equipe de Stanford publicou o **EchoNet-Dynamic** (Ouyang et al., 2020): um modelo que segmenta o ventrículo esquerdo com Dice de **0,92** e um conjunto público de **10.030 vídeos** de eco anotados.

No EchoNet-Dynamic, o especialista marcou o ventrículo em apenas **2 quadros** de cada vídeo, um na diástole e um na sístole. O vídeo, porém, mostra vários batimentos seguidos. Uma rede que segmente **todos os quadros** permite acompanhar a área do ventrículo ao longo do vídeo inteiro e medir **cada batimento**, e não só os dois quadros marcados. É esse o caminho deste trabalho: primeiro segmentar, depois usar a segmentação.

**Objetivo.** Treinar do zero uma rede de segmentação (U-Net com codificador ResNet50) que desenhe o ventrículo esquerdo em cada quadro dos vídeos do EchoNet-Dynamic; analisar onde ela acerta e onde erra; e, a partir da segmentação de todos os quadros, estimar a FE de cada batimento e comparar com a FE do especialista.

**O que este trabalho traz:**
- uma **auditoria do conjunto de dados**, que encontrou vídeos com marcações defeituosas e uma suposição errada no código oficial sobre a ordem dos quadros;
- uma **análise de onde o modelo erra**: por fase do ciclo, pelo tamanho do ventrículo e por faixa de FE;
- um **teste de estabilidade do treino**, repetindo-o com outras sementes;
- uma **estimativa simples da FE de cada batimento** a partir da segmentação, sem nenhum treino extra.

## 2. Trabalhos relacionados

O EchoNet-Dynamic (Ouyang et al., 2020) publicou o conjunto de dados usado aqui e um sistema que segmenta o ventrículo esquerdo com a rede DeepLabV3 (Dice de **0,92**) e estima a FE a partir do vídeo (erro médio de **4,1 pontos**). Os autores lembram que a FE costuma ser medida em um único batimento, com variação entre avaliadores de 7,6% a 13,9%.

A segmentação deste trabalho usa a U-Net (Ronneberger et al., 2015), que classifica cada pixel da imagem; aqui, como ventrículo ou fundo. O lado esquerdo do "U" reduz a imagem para entender o que há nela, o lado direito a amplia de volta para localizar cada coisa, e atalhos entre os dois lados preservam os detalhes, como as bordas (Figura 1).

![Arquitetura U-Net original](figuras/unet_original.png)

**Figura 1.** Arquitetura da U-Net original. O número em cima de cada retângulo é a quantidade de canais e o número ao lado é o tamanho da imagem em pixels. Setas: azul escura, filtro 3×3; vermelha, redução do tamanho pela metade; verde, ampliação para o dobro; cinza, atalho; verde-azulada, camada final. Fonte: Ronneberger, Fischer e Brox (2015), Figura 1.

O lado esquerdo da U-Net foi trocado por uma ResNet50 (He et al., 2016). A ResNet é uma rede de classificação de imagens formada por blocos residuais: em cada bloco, as camadas aprendem só o que falta acrescentar à entrada, que passa direto por um atalho até a saída (Figura 2). Sem a camada final de classificação, ela funciona como codificador, ou *backbone*, da U-Net.

![Bloco residual](figuras/resnet_bloco.png)

**Figura 2.** Bloco residual: as camadas calculam F(x), e o atalho soma a entrada x à saída, que fica F(x) + x. Fonte: He et al. (2016), Figura 2.

U-Nets com ResNet seguem no estado da arte da segmentação médica quando validadas com rigor (Isensee et al., 2024). No mesmo conjunto de dados, Cao et al. (2025) chegaram a Dice de 93,16% com uma U-Net com módulos de atenção.

## 3. Dados

O EchoNet-Dynamic tem **10.030 vídeos** de eco de 112×112 pixels, no corte apical de 4 câmaras (Ouyang et al., 2020). Cada vídeo traz a FE e a marcação do especialista em **2 quadros**, um na diástole e um na sístole. Cada marcação vem como 21 linhas: o eixo longo do ventrículo e 20 cordas perpendiculares a ele. Os dados não podem ser redistribuídos, por isso nenhum vídeo ou imagem está neste repositório. Acesso: https://echonet.github.io/dynamic/

A conferência dos arquivos encontrou:
- 6 vídeos sem marcação, os mesmos que vieram com 768×1024 pixels;
- 93 vídeos com marcações fora do padrão de 21 linhas, duplicadas ou incompletas;
- uma suposição errada no código oficial sobre qual quadro é a diástole. Ele supõe que é o último listado, mas em 10.016 de 10.025 vídeos é o primeiro. Aqui, a diástole é o quadro de maior área.

Depois da limpeza, ficaram **9.931 vídeos**: 7.394 de treino, 1.273 de validação e 1.264 de teste. Cada marcação foi convertida numa máscara, ligando as pontas das 20 cordas num polígono e pintando o interior. Os quadros foram convertidos para tons de cinza.

## 4. Métodos

O fluxograma resume o caminho do trabalho, dos dados à FE de cada batimento.

```mermaid
flowchart TB
    subgraph S1["1 · Dados"]
        direction LR
        A["EchoNet-Dynamic<br/>10.030 vídeos"] --> B["Auditoria<br/>99 vídeos excluídos"]
        B --> C["9.931 vídeos<br/>2 quadros marcados"]
        C --> D["Máscaras<br/>ventrículo × fundo"]
    end
    subgraph S2["2 · Segmentação"]
        direction LR
        E["U-Net + ResNet50<br/>treinada do zero"] --> F["Melhor época<br/>pela validação"]
        F --> G["Teste<br/>Dice 0,924"]
    end
    subgraph S3["3 · Aplicação"]
        direction LR
        H["Segmenta todos<br/>os quadros"] --> I["Curva de área<br/>do ventrículo"]
        I --> J["Picos = diástole<br/>Vales = sístole"]
        J --> K["FE de cada<br/>batimento"]
        K --> L["FE do vídeo<br/>mediana"]
    end
    S1 --> S2 --> S3

    classDef dados fill:#eef2f7,stroke:#5b6b80,color:#1f2a37
    classDef modelo fill:#e3edfb,stroke:#2f6db5,color:#12345e
    classDef app fill:#fdeedd,stroke:#d9822b,color:#5a3410
    class A,B,C,D dados
    class E,F,G modelo
    class H,I,J,K,L app
    style S1 fill:#fafafa,stroke:#c9ced6
    style S2 fill:#fafafa,stroke:#c9ced6
    style S3 fill:#fafafa,stroke:#c9ced6
```

**Modelo.** U-Net com codificador ResNet50, da biblioteca Segmentation Models PyTorch (versão 0.6.0), treinada do zero. Cada bloco da ResNet50 tem 3 camadas, no formato "gargalo" (Figura 3). A ResNet50 é o codificador usado pela EchoNet e foi o melhor de três codificadores testados com a U-Net por Moreira (2024).

![Blocos residuais da ResNet](figuras/resnet_gargalo.png)

**Figura 3.** Bloco simples, de 2 camadas (esquerda), e bloco "gargalo", de 3 camadas, usado na ResNet50 (direita). Fonte: He et al. (2016), Figura 5.

**Treino.** Mesma configuração da EchoNet: entropia cruzada binária, SGD com momento 0,9, taxa de aprendizado 1e-5, lotes de 20 vídeos (40 quadros) e 50 épocas. Os quadros foram normalizados com a média e o desvio-padrão do treino. O modelo final é o da época com menor perda de validação.

**Avaliação.** Dice e IoU, calculados de forma global sobre todos os pixels do teste. O Dice vai de 0, nenhuma sobreposição com o especialista, a 1, sobreposição perfeita. O treino foi repetido com as sementes 0, 1 e 2, com taxas de 1e-5 e 1e-6.

**FE de cada batimento.** O modelo segmenta todos os quadros de cada vídeo, e a área do ventrículo forma uma curva ao longo do tempo. Os picos (diástoles) e os vales (sístoles) são detectados com `find_peaks` (SciPy), com distância mínima de 0,3 s e proeminência mínima de 20% da amplitude, escolhida na validação. Em cada batimento, a variação de área (A_pico − A_vale) / A_pico vira FE pela fórmula **FE = 1 − (1 − variação)^1,5**, que supõe que o ventrículo muda de tamanho sem mudar de forma. A FE do vídeo é a mediana das FEs dos seus batimentos.

## 5. Resultados

### 5.1 Segmentação

O modelo foi treinado por 50 épocas, e a menor perda de validação veio na época 8 (Figura 4). Depois dela, a perda de treino continuou caindo, mas a de validação não melhorou mais.

![Curvas de treino](figuras/curvas_treino.png)

**Figura 4.** Perda de treino e de validação (esquerda) e Dice na validação (direita) ao longo das épocas.

No teste, com 1.264 vídeos e 2.528 quadros marcados, o modelo da época 8 teve:

| | Dice | IoU |
|---|---|---|
| Geral | **0,924** | 0,859 |
| Diástole | 0,934 | 0,876 |
| Sístole | 0,909 | 0,833 |

Calculado quadro a quadro, o Dice teve média de 0,918, mediana de 0,928 e mínimo de 0,591. A EchoNet relatou Dice de 0,92 no teste oficial, que tem 13 vídeos a mais que o deste trabalho.

### 5.2 Estabilidade do treino

| Semente | Taxa 1e-5 | Taxa 1e-6 |
|---|---|---|
| 0 | 0,9240 | 0,9214 |
| 1 | não convergiu | 0,9225 |
| 2 | não convergiu | 0,9225 |

Com a taxa de 1e-5, só a semente 0 convergiu. As sementes 1 e 2 travaram nas primeiras épocas e passaram a desenhar só fundo. Com a taxa de 1e-6, as três convergiram, com Dice de **0,9222 ± 0,0006** (média ± desvio-padrão).

### 5.3 Onde o modelo erra

O erro se concentra na **sístole**, quando o ventrículo está contraído e menor. Nos quadros de sístole, a área desenhada pelo modelo foi maior que a do especialista em **70,9%** dos casos, com diferença mediana de **+6,7%**. Na diástole, a diferença mediana foi de −1,2%. As duas diferenças são sistemáticas (teste de Wilcoxon, p < 0,001), mas a da sístole é bem maior (Figura 5).

O tamanho do ventrículo também pesa. Quanto menor o ventrículo, menor o Dice (Spearman ρ = 0,44). Na sístole, quanto menor o ventrículo, maior o excesso de área desenhado (ρ = −0,41).

![Viés de área](figuras/analise_vies_area.png)

**Figura 5.** Esquerda: área prevista × área do especialista. Direita: Dice de cada quadro × tamanho do ventrículo.

Por faixa de FE, o Dice da sístole cai à medida que a FE aumenta (Figura 6). O Dice por quadro difere entre as três faixas (Kruskal-Wallis, p < 0,001).

| Faixa de FE | Vídeos | Dice diástole | Dice sístole | Excesso de área na sístole (mediana) |
|---|---|---|---|---|
| Reduzida (≤ 40%) | 160 | 0,939 | 0,931 | −0,4% |
| Levemente reduzida (40–50%) | 122 | 0,935 | 0,921 | +2,9% |
| Preservada (≥ 50%) | 982 | 0,933 | 0,901 | +9,4% |

Nos corações que contraem mais, o ventrículo fica menor na sístole, e é aí que o modelo mais exagera a área.

![Dice por faixa de FE](figuras/analise_por_ef.png)

**Figura 6.** Dice por faixa de FE, na diástole e na sístole.

### 5.4 Da segmentação à FE de cada batimento

Nos 1.264 vídeos de teste, a detecção encontrou pelo menos um batimento válido em **99,6%** deles. Só 5 vídeos ficaram sem batimento. Os picos ficaram a até 5 quadros do quadro de diástole marcado pelo especialista em 80,2% dos vídeos, e os vales a até 5 quadros do quadro de sístole em 77,9%.

A variação de área acompanha a FE do especialista, com Spearman ρ = **0,676** (Figura 7).

![Variação de área × FE](figuras/aplicacao_variacao_vs_fe_teste.png)

**Figura 7.** Variação de área (mediana dos batimentos de cada vídeo) × FE do especialista, nos vídeos de teste.

Convertida em FE pela fórmula da seção 4, a estimativa teve, nos 1.259 vídeos com batimento válido:
- erro médio absoluto de **7,3 pontos** de FE, com mediana de 6,1;
- erro de até 5 pontos em **42%** dos vídeos e de até 10 pontos em **75%**;
- viés médio de **−4,1 pontos**: a FE estimada tende a ficar abaixo da do especialista.

Na validação, os números foram praticamente iguais: erro médio de 7,3 pontos e viés de −4,1. A EchoNet, com um modelo treinado especificamente para estimar a FE, relatou erro médio de 4,1 pontos. O viés negativo é coerente com o excesso de área na sístole visto na seção 5.3: um vale maior que o real reduz a variação de área e, com ela, a FE estimada.

## 6. Limitações

- O teste tem 13 vídeos a menos que o oficial, o que torna a comparação com a EchoNet aproximada.
- O modelo exagera a área na sístole, sobretudo em ventrículos pequenos e em corações com FE preservada.
- A FE estimada parte de áreas, não de volumes, e supõe que o ventrículo não muda de forma ao contrair. O erro (7,3 pontos) é maior que o da EchoNet (4,1), e a estimativa fica, em média, abaixo da FE do especialista.
- A referência é a FE do especialista, medida em um único batimento. Como a FE varia entre batimentos, parte do erro de 7,3 pontos pode vir dessa variação, e não do modelo.
- Todos os resultados são de um único conjunto de dados.

## 7. Conclusão

A U-Net com ResNet50, treinada do zero, desenhou o ventrículo esquerdo com Dice de **0,924** no teste, no nível da EchoNet. Com essa segmentação em todos os quadros, foi possível medir **cada batimento** do vídeo e estimar a FE de cada um, sem nenhum treino extra, com erro médio de **7,3 pontos**. O especialista mede um batimento; o modelo mede todos.

**Trabalhos futuros:**
- comparar com a U-Net original, com o codificador simples;
- testar a ResNet50 pré-treinada em fotos comuns (ImageNet);
- estimar a FE pelo método dos discos, a partir de volumes;
- corrigir o viés da FE estimada, com o ajuste feito na validação.

## Como reproduzir

1. Aceite os termos de uso e baixe o EchoNet-Dynamic em https://echonet.github.io/dynamic/.
2. Coloque o arquivo `EchoNet-Dynamic.zip` numa pasta do Google Drive e ajuste o caminho no início do notebook.
3. Abra o notebook no Google Colab com GPU (foi usada uma T4) e rode as células em ordem.

Bibliotecas principais: PyTorch, Segmentation Models PyTorch 0.6.0 e SciPy.

## Estrutura do repositório

- `Trabalho_Final.ipynb`: todo o código, da preparação dos dados à aplicação.
- `figuras/`: figuras usadas neste README.
- `LICENSE`: licença MIT do código.

## Licenças

O código deste repositório está sob a licença MIT (arquivo `LICENSE`). O conjunto de dados EchoNet-Dynamic pertence à Stanford University e segue os termos de uso dela, que proíbem redistribuir, publicar ou reproduzir qualquer parte dos dados. Por isso, o repositório não contém vídeos, imagens ou máscaras do conjunto.

## Referências

- Cao, K.; Zhao, M.; Geng, M.; Zheng, S.; Jung, H. (2025). Left ventricular segmentation method based on optimized UNet and improved CBAM: ESV and EDV tracking study. *PLOS ONE*. doi:10.1371/journal.pone.0325794
- He, K.; Zhang, X.; Ren, S.; Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*, p. 770–778. doi:10.1109/CVPR.2016.90
- Isensee, F.; Wald, T.; Ulrich, C.; Baumgartner, M.; Roy, S.; Maier-Hein, K.; Jaeger, P. F. (2024). nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation. *MICCAI 2024*. arXiv:2404.09556
- Moreira, A. G. (2024). *Análise do desempenho de redes neurais profundas na classificação e segmentação de tumores cerebrais em imagens de ressonância magnética*. Dissertação (Mestrado em Engenharia Elétrica e de Computação) – Universidade Federal do Ceará, Campus de Sobral.
- Ouyang, D. et al. (2020). Video-based AI for beat-to-beat assessment of cardiac function. *Nature*, 580(7802), 252–256. doi:10.1038/s41586-020-2145-8
- Ronneberger, O.; Fischer, P.; Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI 2015*, LNCS 9351, p. 234–241. doi:10.1007/978-3-319-24574-4_28
