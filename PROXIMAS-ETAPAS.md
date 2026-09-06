# FitoScanAI — Próximas Etapas

Documento de planejamento. Liga o estado atual do repositório aos objetivos
específicos do TCC ("COMPRESSÃO DE REDES NEURAIS CONVOLUCIONAIS PARA DIAGNÓSTICO
DE FITOPATOLOGIAS EM DISPOSITIVOS MÓVEIS").

Última revisão: 2026-09-05

---

## 1. Estado atual (o que já existe)

| Item | Situação |
|------|----------|
| Pipeline de dados (notebooks 01–05) | Pronto. Preprocess, EDA, split estratificado 70/15/15, augmentation, stats em JSON |
| Dataset | 4 culturas (citros, milho, soja, cana), 49 classes, 27.250 imagens, 224×224 RGB. **Fortemente desbalanceado (1 a 3.847 imgs/classe)** |
| Modelo baseline (notebook 06) | MobileNetV2 (base congelada + head Dense). Val acc ~89,7%, 20 épocas |
| TCC — Capítulos 1 e 2 | Escritos (introdução, problema, objetivos, referencial teórico) |
| TCC — Capítulos 3, 4, 5 | **Apenas esqueleto** (sumário todo em p.38). Metodologia, resultados e conclusão não redigidos |

### Mapeamento objetivos específicos do TCC × entregue

| Objetivo específico (TCC 1.3.2) | Status |
|---|---|
| Revisar literatura sobre poda, quantização, destilação | Feito (Cap. 2) |
| Selecionar e pré-processar dataset com anotações de doença | Feito (notebooks 01–05) |
| Treinar modelo CNN de referência (linha de base acurácia + custo) | Parcial — falta medir custo (FLOPs, tamanho, latência) do baseline |
| Aplicar técnicas de compressão e comparar | **Não iniciado** |
| Avaliar modelo comprimido em dispositivo móvel real | **Não iniciado** |
| Implementar protótipo de app móvel | **Não iniciado** |

---

## 2. Lacunas críticas antes de avançar

1. **Baseline incompleto como "linha de base".** O TCC precisa comparar
   acurácia *e* custo. Hoje só há acurácia. Falta registrar: nº de parâmetros,
   tamanho do `.h5`/`.tflite`, FLOPs/MACs, latência de inferência (CPU desktop
   como referência).
2. **Fine-tuning não feito.** Base congelada limita o teto. Antes de comprimir,
   descongelar as últimas camadas e re-treinar — o modelo a comprimir deve ser
   o melhor possível, senão a comparação fica enviesada.
3. **Protocolo de avaliação não fixado.** Definir por escrito: seed, conjunto de
   teste travado, métricas (acurácia, precisão, recall, F1 macro — importa por
   causa do desbalanceamento), matriz de confusão, como medir latência
   (nº de runs, warm-up, device).
4. **Desbalanceamento não tratado.** F1 macro vai sofrer. Decidir: class
   weights, oversampling, ou focal loss — e documentar a escolha.

---

## 3. Roadmap de execução

Ordem sugerida. Cada notebook novo segue o padrão dos existentes.

### Fase A — Consolidar o modelo de referência
- [x] `06_model_baseline`: reescrito p/ Colab — treino em 2 etapas (cabeça +
      fine-tuning descongelando top da MobileNetV2), class weights, exporta
      modelo/`class_indices.json`/histórico para o Drive.
- [x] Tratar desbalanceamento — `class_weight` balanced (sklearn).
- [x] Novo notebook `07_baseline_profiling`: mede e exporta para
      `results/baseline_metrics.json` + `results/compression_comparison.json`:
  - nº parâmetros, tamanho do modelo (Keras e TFLite fp32)
  - FLOPs/MACs (`tf.profiler` ou `keras-flops`)
  - latência média de inferência (CPU, 100 runs, com warm-up)
  - acurácia / precisão / recall / F1 macro no teste + matriz de confusão

### Fase B — Técnicas de compressão (núcleo do TCC)
Notebooks **escritos** (`08`, `09`, `10`) — rodar após o `07`. Helpers comuns em
`notebooks/fitoscan_utils.py` (copiar para `MyDrive/TCC/`).

- [x] `08_pruning`: `prune_low_magnitude` + `PolynomialDecay` + fine-tuning 4
      épocas. Sparsidades 50/70/80%. Exporta `.tflite` dynamic-range.
- [x] `09_quantization`: dynamic range, float16, int8 full (dataset
      representativo) e QAT.
- [x] `10_distillation`: professor = base (alpha 1.0); aluno = MobileNetV2
      alpha 0.35. Loss CE + KL com temperatura (Distiller Keras 3).
      → se o aluno ficar fraco, trocar professor por EfficientNetB0.
- [ ] `11_combined` (opcional, se der tempo): pruning + quantização no mesmo
      modelo — geralmente o melhor trade-off para edge.

Para todos: exportar `.tflite`, medir os mesmos itens da Fase A. Montar tabela
comparativa única em `results/compression_comparison.csv`.

### Fase C — Avaliação em dispositivo móvel
- [ ] Definir device alvo (1 Android real; anotar modelo, SoC, RAM).
- [ ] Rodar os `.tflite` via **TFLite Benchmark Tool** (adb) — mede latência,
      pico de memória, uso por op. Não precisa do app ainda.
- [ ] Tabela: modelo × tamanho × latência no device × acurácia × queda de acurácia.
- [ ] Escolher o modelo vencedor com base no trade-off.

### Fase D — Protótipo do app
Escopo mínimo (é protótipo, não produto):
- [ ] App Android (Kotlin + CameraX + TFLite `Interpreter`, ou Flutter +
      `tflite_flutter`). Uma tela: capturar/selecionar foto → rodar modelo →
      mostrar top-3 classes + confiança.
- [ ] Empacotar o `.tflite` vencedor + labels no assets.
- [ ] Testar offline (modo avião) — é o ponto central da justificativa do TCC.
- [ ] Screenshots + medição de latência real no app para o Cap. 4.

### Fase E — Redação (paralela às fases B–D)
- [ ] **Cap. 3 Metodologia**: escrever conforme executa cada fase (dataset,
      arquitetura base, hiperparâmetros, cada técnica de compressão, ferramentas,
      protocolo, métricas, app).
- [ ] **Cap. 4 Resultados**: preencher com as tabelas geradas em `results/`.
      Gráficos: acurácia vs tamanho, acurácia vs latência, Pareto trade-off.
- [ ] **Cap. 5 Conclusão**: responder a pergunta de pesquisa (p.17), limitações,
      trabalhos futuros.
- [ ] Preencher RESUMO / ABSTRACT / palavras-chave.
- [ ] Corrigir "REFERENCIAL TEORICO" → "TEÓRICO" no título do Cap. 2.
- [ ] Popular LISTA DE TABELAS (hoje vazia).

---

## 4. Riscos / decisões em aberto

- **Dataset de campo vs laboratório.** O TCC promete robustez a iluminação e
  resolução de campo, mas o dataset parece ser de folhas controladas. Ou
  consegue-se um subconjunto de campo para teste, ou vira limitação explícita no
  Cap. 5.
- **49 classes com classes de 1 imagem.** Classes com <10 imagens provavelmente
  precisam ser agrupadas ou removidas — decidir e justificar.
- **Professor para destilação.** Se o baseline MobileNetV2 já é pequeno, treinar
  um professor maior (EfficientNetB0/ResNet50) só para destilar.
- **Escopo do app.** Manter mínimo. O mérito do TCC está na compressão, não na UI.

---

## 5. Ordem prática de ataque (resumo)

1. Fine-tuning + class weights no baseline
2. `07_baseline_profiling` (linha de base completa)
3. `08_pruning` → `09_quantization` → `10_distillation`
4. Tabela comparativa consolidada
5. Benchmark `.tflite` no Android via adb
6. App protótipo com o modelo vencedor
7. Redigir Cap. 3 → 4 → 5

Cada notebook fecha uma linha da tabela do Cap. 4. Quando a tabela estiver
completa, o TCC está pronto para redação final.
