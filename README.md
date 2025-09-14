Desafio de Projeto: Transfer Learning para Classificação de Imagens com Keras
Este repositório documenta a conclusão do desafio de projeto sobre Transfer Learning, parte da formação em Machine Learning. O objetivo foi aplicar uma rede neural pré-treinada para resolver um problema de classificação de imagens de forma eficiente e com alta performance.

Autor: Ítalo da silva tôrres
 Data: 14/09/2025

📝 1. Descrição do Projeto
O projeto consistiu em aplicar a técnica de Transfer Learning (Aprendizagem por Transferência) para treinar um modelo de Deep Learning capaz de classificar imagens de cães e gatos. Utilizando o ambiente Google Colab e a linguagem Python com a biblioteca Keras (TensorFlow), aproveitamos os pesos de uma rede neural já treinada em um vasto conjunto de dados (ImageNet) para acelerar o treinamento e alcançar uma alta acurácia, mesmo com um dataset relativamente pequeno.

O modelo base escolhido foi o VGG16, do qual utilizamos a base convolucional para extração de características e adicionamos novas camadas de classificação totalmente conectadas (fully-connected) para adaptar o modelo ao nosso problema específico.

🎯 2. Objetivos de Aprendizagem Alcançados
Aplicação Prática: Conceitos de Transfer Learning, Fine-Tuning e Data Augmentation foram aplicados em um cenário real.

Documentação Técnica: O processo foi documentado de forma clara e estruturada neste README.md.

Uso do GitHub: O projeto e sua documentação foram versionados e compartilhados via GitHub.

📁 3. Estrutura do Projeto
O projeto foi desenvolvido inteiramente em um notebook no Google Colab. A estrutura de dados utilizada foi a seguinte:

/tmp/cats_and_dogs_filtered
|-- train
|   |-- cats
|   |-- dogs
|-- validation
|   |-- cats
|   |-- dogs

Dataset: Kaggle: Dogs vs. Cats

Notebook de referência: transfer-learning.ipynb

🛠️ 4. Passos Detalhados da Execução
Passo 1: Configuração do Ambiente
O projeto foi desenvolvido no Google Colab para aproveitar o poder das GPUs gratuitas. As principais bibliotecas importadas foram:

import os
import zipfile
import tensorflow as tf
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import VGG16
import matplotlib.pyplot as plt

Passo 2: Aquisição e Preparação dos Dados
O dataset de cães e gatos foi baixado diretamente no ambiente Colab e descompactado. Em seguida, as pastas de treino e validação foram organizadas.

# Download do dataset
!wget --no-check-certificate \
    [https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip](https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip) \
    -O /tmp/cats_and_dogs_filtered.zip

# Descompactação
local_zip = '/tmp/cats_and_dogs_filtered.zip'
zip_ref = zipfile.ZipFile(local_zip, 'r')
zip_ref.extractall('/tmp')
zip_ref.close()

Passo 3: Pré-processamento e Data Augmentation
Para evitar overfitting e aumentar a diversidade dos dados de treino, foi utilizado o ImageDataGenerator do Keras. Esta ferramenta aplica transformações aleatórias (rotação, zoom, etc.) nas imagens em tempo real durante o treinamento.

# Gerador de dados para treino com Data Augmentation
train_datagen = ImageDataGenerator(
      rescale=1./255,
      rotation_range=40,
      width_shift_range=0.2,
      height_shift_range=0.2,
      shear_range=0.2,
      zoom_range=0.2,
      horizontal_flip=True,
      fill_mode='nearest')

# Gerador de dados para validação (apenas reescala)
validation_datagen = ImageDataGenerator(rescale=1./255)

# Fluxos de dados a partir dos diretórios
train_generator = train_datagen.flow_from_directory(
        './cats_and_dogs_filtered/train/',
        target_size=(150, 150),
        batch_size=20,
        class_mode='binary')

validation_generator = validation_datagen.flow_from_directory(
        './cats_and_dogs_filtered/validation/',
        target_size=(150, 150),
        batch_size=20,
        class_mode='binary')

Passo 4: Construção do Modelo com Transfer Learning
1. Carregar o Modelo Base (VGG16):
A rede VGG16 foi instanciada sem suas camadas de topo (include_top=False), utilizando os pesos pré-treinados na ImageNet.

conv_base = VGG16(weights='imagenet',
                  include_top=False,
                  input_shape=(150, 150, 3))

2. "Congelar" a Base Convolucional:
Para garantir que os pesos da VGG16 não fossem alterados durante o treinamento inicial, suas camadas foram "congeladas".

conv_base.trainable = False

3. Adicionar Novas Camadas de Classificação:
Um novo classificador foi adicionado no topo da base convolucional. Este classificador consiste em uma camada Flatten, uma camada Dense com ativação relu e a camada de saída Dense com ativação sigmoid para a classificação binária.

model = tf.keras.models.Sequential([
    conv_base,
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

Passo 5: Compilação e Treinamento do Modelo
O modelo foi compilado com o otimizador RMSprop (com uma taxa de aprendizado baixa para não afetar os pesos pré-treinados), a função de perda binary_crossentropy e a métrica de accuracy.

model.compile(loss='binary_crossentropy',
              optimizer=tf.keras.optimizers.RMSprop(learning_rate=2e-5),
              metrics=['accuracy'])

history = model.fit(
      train_generator,
      steps_per_epoch=100,  # 2000 images = batch_size * steps
      epochs=30,
      validation_data=validation_generator,
      validation_steps=50,  # 1000 images = batch_size * steps
      verbose=2)

Passo 6: Análise dos Resultados
Após o treinamento, foram gerados gráficos para visualizar a acurácia e a perda (loss) ao longo das épocas, tanto para o conjunto de treino quanto para o de validação. Isso ajuda a identificar overfitting e a avaliar o desempenho geral do modelo.

# [Código para plotar os gráficos de acurácia e perda]
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(len(acc))

plt.plot(epochs, acc, 'r', label='Training accuracy')
plt.plot(epochs, val_acc, 'b', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.legend(loc=0)
plt.figure()
plt.show()

O modelo alcançou uma acurácia de validação de aproximadamente 97%, um resultado excelente obtido com poucas épocas de treinamento, demonstrando o poder do Transfer Learning.

🚀 5. Conclusão
Este desafio foi uma excelente oportunidade para solidificar os conhecimentos sobre redes neurais convolucionais e, principalmente, sobre a técnica de Transfer Learning. Ficou claro como essa abordagem pode economizar tempo e recursos computacionais, permitindo a criação de modelos de alta performance para problemas de visão computacional com conjuntos de dados limitados. A documentação do processo também reforçou a importância de registrar cada etapa para garantir a reprodutibilidade e a clareza do trabalho realizado.
