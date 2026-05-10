Perfeito — vou te estruturar isso como **tarefas claras de README**, no padrão de projeto (checklist + objetivo + entregável). Você pode literalmente colar isso no seu repo.

---

# 📋 Próximas Tarefas — Agroveo Scan (pós-download do dataset)

## 🔹 Fase 2 — Preparação dos Dados

---

## ✅ 2.1 — Verificação do Dataset (Sanidade)

**Objetivo:**
Garantir que o dataset está íntegro, organizado e adequado para treinamento.

**Tarefas:**

* [ ] Listar todas as classes (doenças)
* [ ] Contar número de imagens por classe
* [ ] Gerar tabela de distribuição (`classe × quantidade`)
* [ ] Plotar gráfico de distribuição
* [ ] Visualizar amostras de imagens aleatórias

**Critérios de validação:**

* Nenhuma classe vazia
* Sem arquivos corrompidos
* Distribuição compreendida (mesmo que desbalanceada)

**Entregáveis:**

* `results/distribuicao_classes.png`
* Estatísticas para o TCC (Capítulo 3)

---

## ✅ 2.2 — Split Treino / Validação / Teste (70/15/15)

**Objetivo:**
Criar um dataset confiável para treinamento e avaliação.

**Tarefas:**

* [ ] Dividir cada classe em:

  * 70% treino
  * 15% validação
  * 15% teste
* [ ] Garantir divisão estratificada
* [ ] Fixar `random_seed = 42`
* [ ] Criar estrutura:

```
data/processed/
├── train/
├── val/
├── test/
```

**Critérios de validação:**

* Nenhuma imagem repetida entre splits
* Mesma proporção de classes em todos os conjuntos

**Entregáveis:**

* Dataset organizado em `data/processed/`

---

## ✅ 2.3 — Pipeline de Data Augmentation

**Objetivo:**
Aumentar a robustez do modelo para condições reais.

**Tarefas:**

* [ ] Normalizar imagens (`pixels / 255`)
* [ ] Aplicar augmentation no treino:

  * rotação
  * zoom
  * deslocamento
  * brilho
  * flip horizontal
* [ ] Criar generators:

  * `train_generator`
  * `val_generator`
  * `test_generator`

**Critérios de validação:**

* Augmentation aplicado apenas no treino
* Val/test sem alteração (apenas normalização)

**Entregáveis:**

* Pipeline funcional de dados
* `results/augmentation_exemplos.png`

---

## ✅ 2.4 — Documentação do Dataset

**Objetivo:**
Registrar informações para reprodutibilidade e TCC.

**Tarefas:**

* [ ] Calcular:

  * total de imagens
  * total de classes
  * tamanho de cada split
* [ ] Registrar:

  * resolução (224x224)
  * normalização
  * seed utilizada
* [ ] Salvar em JSON

**Entregáveis:**

* `results/dataset_stats.json`

---

# 🔹 Próxima Fase (após concluir acima)

## 🔜 Fase 3 — Modelo Base

**Próximo passo:**

* Treinar MobileNetV2 sem compressão

---

# 🎯 Resumo do que fazer agora

```text
[AGORA]
✔ Verificar dataset

[EM SEGUIDA]
→ Fazer split (70/15/15)

[DEPOIS]
→ Data augmentation
→ Preparar generators
```

---

Se quiser, posso te mandar o próximo README já no mesmo formato para **Fase 3 (treinamento do modelo base)** — que é onde o projeto começa a ficar interessante de verdade.



# 📂 Estrutura dos Notebooks
01_dataset_exploration.ipynb
👉 Primeiro contato com os dados
listar classes
contar imagens por classe
plotar distribuição
visualizar imagens
02_data_split.ipynb
👉 Criar dataset correto
split 70/15/15
estrutura train/val/test
garantir reprodutibilidade (seed)
03_data_augmentation.ipynb
👉 Preparar dados pro modelo
ImageDataGenerator
augmentation (rotação, zoom, brilho…)
criar generators
04_dataset_statistics.ipynb
👉 Gerar dados pro TCC
total de imagens
total de classes
tamanho dos splits
salvar JSON