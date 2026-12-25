# Summary of the Lecture I2DL / I2DL 课程讲义总结

**Introduction to Deep Learning (IN2346)**  
Technische Universität München (TUM)  
Based on the lectures of Prof. Niessner, Prof. Leal-Taixé, Prof. Dai, and Prof. Cremers.  
Compiled from the supplied 2026 lecture notes.

> 本文档保留原讲义的章节编号、知识点、注意事项、公式、代码、考试模拟题与参考答案。每个英文段落之后紧跟中文翻译。

## Contents / 目录

1. [Machine Learning Basics / 机器学习基础](#i-machine-learning-basics--机器学习基础)
2. [Neural Networks / 神经网络](#ii-neural-networks--神经网络)
3. [Convolutions / 卷积](#iii-convolutions--卷积)
4. [Optimization / 优化](#iv-optimization--优化)
5. [Popular Architectures / 常见架构](#v-popular-architectures--常见架构)
6. [Recurrent Neural Networks and Transformers / 循环神经网络与 Transformer](#vi-recurrent-neural-networks-and-transformers--循环神经网络与-transformer)
7. [Appendix / 附录](#vii-appendix--附录)

---

# I Machine Learning Basics / 机器学习基础

## I.1 Tasks in Machine Learning / 机器学习任务

- **Supervised learning:** Supervised learning is a type of learning in which the model is trained on an existing and fixed ground truth for the task at hand: classes for classification, depth values for depth estimation, facial key-points, or the next correct letter in a sentence.

  **监督学习：**监督学习是利用任务对应的、已存在且固定的真实标注（ground truth）训练模型的方法，例如分类中的类别、深度估计中的深度值、人脸关键点，或句子中的下一个正确字母。

- **Unsupervised learning:** Unsupervised learning is a type of learning in which the model is trained on data without ground truth. The model is expected to find patterns in the data, which can be used for clustering, dimensionality reduction, or generative tasks, such as Autoencoders.

  **无监督学习：**无监督学习不依赖真实标注训练模型，而是让模型从数据中发现模式，并将这些模式用于聚类、降维或生成任务，例如 Autoencoder（自编码器）。

- **Classification:** Classification is a discrete goal in which the model assigns the input to one of the $C$ classes. This also applies to semantic segmentation, where each pixel is assigned to one of the $C$ classes. Classification can be supervised, using labeled data, or unsupervised, using clustering. Examples include image classification, object detection, semantic segmentation, and sentence completion.

  **分类：**分类是离散目标：模型将输入分配到 $C$ 个类别中的一个。语义分割也属于分类，因为每个像素都被分配到 $C$ 个类别之一。分类可以通过有标注数据进行监督学习，也可以通过聚类进行无监督学习。例子包括图像分类、目标检测、语义分割和句子补全。

- **Regression:** Regression is a continuous goal in which the model predicts a continuous value, either bounded or unbounded to a range. Examples include depth estimation and facial key-point detection.

  **回归：**回归是连续目标：模型预测一个连续值，该值可以限制在某个范围内，也可以不受范围限制。例子包括深度估计和人脸关键点检测。

## I.2 Datasets and Dataloaders / 数据集与数据加载器

> **NOTE:** This section refers to Exercise 03: Datasets and Data Loaders.

> **注意：**本节对应练习 03：Datasets and Data Loaders（数据集与数据加载器）。

### I.2.a Datasets - general notes / 数据集 - 一般说明

- Datasets are the core of machine learning. They are the most important part, and their quality and quantity can make or break a project. Machine learning models are data-driven: everything they can learn and use is contained in the data they are given.

  数据集是机器学习的核心，也是最重要的部分；数据集的质量和数量可能决定项目成败。机器学习模型是 data-driven（数据驱动）的：模型能够学习和使用的一切都包含在所提供的数据中。

- Datasets are usually split into three parts: the training set, validation set, and test set.

  数据集通常分为三部分：training set（训练集）、validation set（验证集）和 test set（测试集）。

  - The training set is used to train the model. It is the only data that the model sees during training and usually makes up the largest portion of the overall dataset.

    训练集用于训练模型，是模型在训练过程中唯一直接看到的数据，通常占整个数据集的最大部分。

  - The validation set is an unseen part of the dataset. It is commonly said to be used for tuning the model hyperparameters, but it is more importantly used to evaluate the model during training. This matters because the model can overfit the training data, and the validation set is the main tool for detecting this.

    验证集是模型未见过的数据。人们常说它用于调节模型的 hyperparameters（超参数），但更重要的是，它用于训练期间评估模型。模型可能对训练数据产生 overfitting（过拟合），而验证集是检测这一现象的主要工具。

  - The test set is the final part of the dataset and should be kept as unbiased as possible: no optimization choice should be made according to it. It is common to argue that the test split should be used only once. This is because it represents truly unseen data only if developers do not make architectural choices based on its performance.

    测试集是数据集的最后一部分，应尽可能保持无偏：不能根据测试集表现做优化选择。通常认为测试集应只使用一次，因为只有在开发者不依据测试集表现调整架构时，它才能真正代表未见数据。

  - It is important to shuffle the dataset. Otherwise, different splits may be highly biased. For example, the training set might contain only daytime images while the test set contains only nighttime images.

    必须 shuffle（打乱）数据集，否则不同划分可能严重偏置。例如，训练集可能只有白天拍摄的图像，而测试集只有夜间图像。

  - Common split ratios are ${80\%,10\%,10\%\}$ and ${70\%,15\%,15\%\}$. The training set is always the largest because it is the only split used to train the model.

    常见的划分比例有 ${80\%,10\%,10\%\}$ 和 ${70\%,15\%,15\%\}$。训练集始终最大，因为只有训练集用于训练模型。

- It is important to shuffle the dataset before splitting it. Otherwise, the splits may not represent the same overall distribution; for example, the training set could contain daytime images and the test set nighttime images.

  在划分数据集之前打乱数据非常重要，否则各子集可能不能代表同一个总体分布；例如训练集全是白天图像，而测试集全是夜间图像。

- A dataset represents a distribution, but only a sub-part of the real-world distribution. It is limited by the available data, and no matter how large it is, a modern finite dataset cannot fully represent the real-world distribution.

  数据集代表某个分布，但只是现实世界分布的一部分。它受到可获得数据的限制；无论多大，现代有限数据集都无法完全表示现实世界分布。

### I.2.b Datasets - Programming notes / 数据集 - 编程说明

In modern deep learning frameworks, datasets are usually represented as classes. Two main methods need to be implemented:

在现代深度学习框架中，数据集通常表示为类。需要实现两个主要方法：

- `__len__`: This method returns the length of the dataset. The data loader uses it to know how many samples are in the dataset.

  `__len__`：返回数据集长度，data loader（数据加载器）据此知道数据集包含多少样本。

- `__getitem__`: This method returns the $i$-th element of the dataset. It returns one sample, not a batch. The data loader calls it multiple times to construct a batch. Within this method, a sample can be loaded from disk, normalized, transformed, or otherwise changed, together with its label if one exists.

  `__getitem__`：返回数据集中的第 $i$ 个元素。它返回单个样本，而不是一批样本；数据加载器会多次调用该方法来组成 batch（批次）。在该方法中，可以从磁盘读取样本、进行 normalization（归一化）、变换或其他处理，并同时返回标签（如果存在）。

### I.2.c Data augmentation / 数据增强

Data augmentation is a technique used to artificially increase the size of a dataset. It is especially useful when the dataset is small and the model is prone to overfitting. It is common in computer vision, where images can be flipped, rotated, cropped, and so on.

Data augmentation 是通过人为变换来“虚拟增加”数据集规模的技术。当数据集较小且模型容易过拟合时尤其有用。在计算机视觉中很常见，例如对图像进行翻转、旋转或裁剪。

- It is considered a regularization technique because it helps the model generalize better.

  它被视为一种 regularization（正则化）技术，因为它能帮助模型更好地泛化。

- It does **not** increase the physical size of the dataset. At each epoch, the model sees a different version of the data with some probability $p$.

  它**不会**增加数据集的物理大小；在每个 epoch（训练轮次）中，模型以一定概率 $p$ 看到数据的不同变体。

- Unlike normalization and other preprocessing, data augmentation is applied only to the training set, not to the validation or test sets.

  与 normalization（归一化）等预处理不同，数据增强只应用于训练集，而不应用于验证集或测试集。

- The transformation must fit the problem. For example, flipping medical images may be inappropriate because the left and right sides of the body differ. Rotating digit images by $180^\circ$ can turn a 6 into a 9.

  变换必须符合任务。例如，医学图像不适合随意翻转，因为身体左右两侧不同；将数字图像旋转 $180^\circ$ 可能把 6 变成 9。

### I.2.d Data processing / 数据处理

Data processing is the general name for techniques applied to data before it is fed to the model.

Data processing（数据处理）是对输入模型前的数据所做技术的总称。

- **Standardization (Z-score normalization):** Standardization transforms data to have zero mean and unit variance, which helps stabilize gradient-based optimization:

  **标准化（Z-score normalization）：**标准化将数据变换为零均值、单位方差，有助于稳定基于梯度的优化：

  $$x_{\mathrm{std}} = \frac{x-\mu}{\sigma}$$

  where $\mu$ is the mean and $\sigma$ is the standard deviation of the training set.

  其中 $\mu$ 是训练集均值，$\sigma$ 是训练集标准差。

- **Normalization:** Normalization scales data to a certain range. Inputs should have a reasonable magnitude so that gradients do not explode or vanish. It also makes network inputs more consistent and eases learning. A common range is $[0,1]$ or $[-1,1]$:

  **归一化：**归一化将数据缩放到指定范围。输入应具有合理的数值幅度，以避免梯度爆炸或消失；它也能使网络输入更一致，从而简化学习。常见范围是 $[0,1]$ 或 $[-1,1]$：

  $$x_{\mathrm{norm}}=\frac{x-x_{\min}}{x_{\max}-x_{\min}}$$

  where $x_{\min}$ and $x_{\max}$ are the minimum and maximum values of the dataset.

  其中 $x_{\min}$ 和 $x_{\max}$ 是数据集的最小值和最大值。

- These techniques are applied to each sample and are usually implemented in `__getitem__`. Unlike data augmentation, they are applied to all splits because the model expects the data to have the same format.

  这些技术作用于每个样本，通常在 `__getitem__` 中实现。与数据增强不同，它们应用于所有数据划分，因为模型要求输入具有相同格式。

### I.2.e Dataloaders / 数据加载器

Dataloaders are classes used to load data from a dataset and create batches of samples. They shuffle the data and create batches, and are usually used in the training loop.

Dataloader（数据加载器）是从数据集中读取数据并创建样本批次的类。它们负责打乱数据、生成批次，通常用于训练循环。

## I.3 Exam questions / 考试题

### I.3.a Questions / 题目

1. What is the difference between supervised and unsupervised learning?  
   监督学习和无监督学习有什么区别？
2. What is the difference between classification and regression?  
   分类和回归有什么区别？
3. What advantages does unsupervised learning have over supervised learning?  
   相较于监督学习，无监督学习有什么优势？
4. Give an example from the class where unsupervised learning was used to improve accuracy.  
   举出课程中使用无监督学习提升准确率的例子。
5. **K-means:**
   - What is the K-means clustering algorithm?
   - What is its key hyperparameter?
   - What are the consequences of a value that is too small or too large?

   **K-means：**什么是 K-means 聚类算法？它的关键超参数是什么？超参数过小或过大分别有什么后果？
6. **PCA:**
   - What is PCA?
   - What deep learning architecture could perform a similar task? Why is the deep learning method preferable for real-world problems?

   **PCA：**什么是 PCA？哪种深度学习架构可以完成类似任务？为什么深度学习方法更适合真实世界问题？
7. **Data splits:**
   - Why is it important to shuffle data before splitting it?
   - What are common split ratios?
   - Why is the training set larger?
   - When can the split ratio be more even, or less even?
   - What is a consequence of a validation set that is too small?
   - What can a deep learning engineer do to overcome a training set that is too small?

   **数据划分：**为什么划分前要打乱数据？常见比例是什么？为什么训练集更大？何时可以让比例更平均，何时应更不平均？验证集过小会有什么后果？如何应对训练集过小？
8. Why not use the validation set as part of training and use only the test set for validation?  
   为什么不把验证集也用于训练、只用测试集做验证？
9. What is the main issue with modern dataset sizes, and why?  
   现代数据集规模的主要问题是什么？为什么？
10. To which part of the dataset should data augmentation be applied, and why?  
    数据增强应应用于数据集的哪一部分？为什么？
11. What is the difference between data augmentation and data processing such as normalization?  
    数据增强与归一化等数据处理技术有什么区别？
12. Why is the mean and standard deviation calculated only over the training set?  
    为什么均值和标准差只在训练集上计算？

### I.3.b Answers / 参考答案

1. Supervised learning uses an existing fixed ground truth for the task, such as classes, depth values, facial key-points, or the next letter. Unsupervised learning uses data without ground truth and discovers patterns for clustering, dimensionality reduction, or generation.

   监督学习使用任务对应的固定真实标注，例如类别、深度值、人脸关键点或下一个字母；无监督学习不使用真实标注，而是发现可用于聚类、降维或生成的模式。

2. Classification is a discrete goal that assigns an input to one of $C$ classes. Regression is a continuous goal that predicts a continuous value, such as depth or a facial key-point location.

   分类是将输入分配到 $C$ 个离散类别之一；回归是预测连续值，例如深度或人脸关键点位置。

3. Labeled data is expensive and sometimes impossible to obtain. Unsupervised learning can find patterns for downstream tasks without manually labeling the data, avoiding human labeling errors. A note from the lecture: unsupervised settings can learn richer representations; for example, a language model trained for next-letter completion can learn sentiment features without explicit sentiment labels.

   标注数据昂贵，有时甚至无法获得。无监督学习可以发现用于下游任务的模式，无需人工标注，也可避免人工标注错误。讲义还指出，无监督设定可以学习更丰富的表示；例如，以“下一个字母预测”为训练目标的语言模型可以在没有情感标签的情况下学习情感特征。

4. An Autoencoder was used to reconstruct unlabeled data and create a feature extractor. The encoder was then used to train a classifier on a much smaller labeled dataset (Exercise 08).

   课程中使用 Autoencoder 重建无标签数据，得到 feature extractor（特征提取器），再使用 encoder（编码器）在规模小得多的有标签数据集上训练分类器（练习 08）。

5. **K-means:**
   - K-means is an unsupervised algorithm that clusters data into $K$ clusters. It iteratively assigns data to the nearest cluster and recomputes cluster centers until convergence.
   - The key hyperparameter is the number of clusters $K$.
   - If $K$ is too small, dissimilar clusters may be merged (underfitting). If $K$ is too large, similar clusters may be split (overfitting).

   **K-means：**K-means 是将数据聚为 $K$ 个簇的无监督算法。它反复把数据分配给最近的簇并重新计算簇中心，直到收敛。关键超参数是簇数 $K$；$K$ 过小会合并不相似的簇（欠拟合），过大会拆分相似的簇（过拟合）。

6. PCA is a linear dimensionality-reduction technique that reduces the number of features while retaining the most important ones. An Autoencoder can perform a similar task and is nonlinear, so it can learn more complex features and support tasks such as classification and regression.

   PCA 是线性降维技术，在保留最重要特征的同时减少特征数量。Autoencoder 可以完成类似任务，而且是非线性的，因此能学习更复杂的特征，并支持分类、回归等更复杂任务。

7. 
   - Shuffling avoids biased splits that do not represent the same distribution. It also prevents the model from learning the ordering of the data.
   - Common ratios are ${80\%,10\%,10\%\}$ and ${70\%,15\%,15\%\}$.
   - The training set is largest because it is the only split used to fit the model.
   - The ratios can be more even when the dataset is large enough and the model is not prone to overfitting.
   - A validation set that is too small may fail to detect overfitting.
   - Data augmentation can artificially increase the number of samples the model sees, although not the physical dataset size.

   **数据划分：**打乱可以避免有偏划分，并防止模型学习数据顺序。常见比例为 ${80\%,10\%,10\%\}$ 或 ${70\%,15\%,15\%\}$。训练集最大，因为只有它用于拟合模型。数据集足够大且模型不易过拟合时，比例可以更平均。验证集过小可能无法检测过拟合；可以使用数据增强增加模型实际看到的样本数量。

8. Without a validation set, overfitting cannot be detected reliably. The test set should remain the most unbiased unseen segment and should not be used to validate the training process.

   没有验证集就无法可靠检测过拟合。测试集应保持为最无偏的未见数据，不应被用于验证训练过程。

9. Modern datasets are finite and limited by available data, so they cannot represent the complete real-world distribution. Data collection is expensive in both time and resources.

   现代数据集是有限的，受可获得数据限制，无法表示完整的现实世界分布；数据收集在时间和资源方面都很昂贵。

10. Data augmentation is applied only to the training set as regularization, to improve generalization and prevent overfitting. It is not applied to validation or test data because those sets should represent the original problem distribution.

    数据增强只应用于训练集，作为正则化以提升泛化并防止过拟合。验证集和测试集应代表原始问题分布，因此不应使用数据增强。

11. Data augmentation artificially increases the variety of the training data and is applied only to the training split. Processing techniques such as normalization preprocess every split so that all model inputs have the same format.

    数据增强人为增加训练数据的多样性，只作用于训练集；归一化等处理技术对所有划分进行预处理，使模型输入具有相同格式。

12. The mean and standard deviation are computed only from the training set to keep validation and test evaluation unbiased. Statistics from the test set are also information that the model could indirectly learn.

    只用训练集计算均值和标准差，是为了保持验证和测试评估的无偏性。测试集统计量也属于模型可能间接学习到的信息。

---

# II Neural Networks / 神经网络

## II.1 Neural Networks / 神经网络

Neural networks can be defined as a series of functions $f(x),g(x),h(x),\ldots$ composed together:

神经网络可以定义为一系列复合在一起的函数 $f(x),g(x),h(x),\ldots$：

$$y=h(g(f(x)))$$

In a network sketch, circles (nodes) represent neurons and lines (edges) represent connections, whose learnable values are the weights. Each neuron holds one value. A common notation is $x_{l,i,o}$, where $l$ is the layer index, $i$ the input-neuron index, and $o$ the output-neuron index. Neural networks usually represent nonlinear functions by applying nonlinear activation functions to hidden-layer outputs.

在网络示意图中，圆（节点）表示神经元，线（边）表示连接，其可学习数值就是权重。每个神经元保存一个值。常用记号为 $x_{l,i,o}$，其中 $l$ 是层索引，$i$ 是输入神经元索引，$o$ 是输出神经元索引。神经网络通常通过对隐藏层输出应用非线性激活函数来表示非线性函数。

Each group of connections between two neuron groups is a layer, corresponding to functions such as $f$, $g$, and $h$. The first layer is the input layer, the last is the output layer, and intermediate layers are hidden layers. The number of hidden layers and neurons in each layer define the network architecture. Architecture is a hyperparameter that must be tuned.

两组神经元之间的一组连接就是一层，对应 $f$、$g$、$h$ 等函数。第一层是输入层，最后一层是输出层，中间的是隐藏层。隐藏层数量以及每层神经元数量共同定义网络 architecture（架构），架构是需要调节的超参数。

In practice, computers process a batch of inputs at once. All inputs are computed in parallel but independently.

实际计算中，计算机一次处理一批输入；这些输入并行计算，但彼此独立。

For an affine layer, also called a fully connected layer, the matrix form is:

对于 affine layer（仿射层），也称 fully connected layer（全连接层），矩阵形式为：

$$Y=XW+b$$

with

$$X\in\mathbb{R}^{N\times D},\qquad W\in\mathbb{R}^{D\times M},\qquad b\in\mathbb{R}^{M},$$

where $N$ is the batch size, $D$ the number of features per sample, and $M$ the number of neurons. The output has shape $\mathbb{R}^{N\times M}$.

其中 $N$ 是 batch 中样本数，$D$ 是每个样本的特征数，$M$ 是该层神经元数，输出形状为 $\mathbb{R}^{N\times M}$。

In programming, NumPy and PyTorch broadcast the row vector $b$ into an $N\times M$ matrix by copying it $N$ times. Mathematically, the bias addition is:

在编程中，NumPy 和 PyTorch 会把行向量 $b$ 复制 $N$ 次，广播为 $N\times M$ 矩阵。从数学上说，加偏置应写为：

$$Y=XW+\mathbf{1}_N b,$$

where $\mathbf{1}_N$ is an $N\times 1$ column vector of ones.

其中 $\mathbf{1}_N$ 是由 1 组成的 $N\times 1$ 列向量。

### II.1.a Fully Connected Layer / 全连接层

A fully connected layer (FC) is also called an affine layer or dense layer:

Fully connected layer（FC，全连接层）也称 affine layer（仿射层）或 dense layer（稠密层）：

$$Y=XW+b,$$

where $X_{N\times D}$ is the input, $W_{D\times M}$ the weight matrix, and $b_{1\times M}$ the bias vector. Both $W$ and $b$ are learnable. A network mainly built from FC layers is a Fully Connected Network (FCN), also called a Multi-Layer Perceptron (MLP).

其中 $X_{N\times D}$ 是输入，$W_{D\times M}$ 是权重矩阵，$b_{1\times M}$ 是偏置向量。$W$ 和 $b$ 都是可学习变量。主要由全连接层组成的网络称为 Fully Connected Network（FCN，全连接网络），也称 Multi-Layer Perceptron（MLP，多层感知机）。

Every input neuron is connected to every output neuron. Therefore, the number of weights is the product of input and output neuron counts, and the number of biases equals the number of output neurons. FC layers capture global features well but struggle with local features; convolutional layers are used for that purpose later.

每个输入神经元都连接到每个输出神经元。因此，权重数量等于输入神经元数乘以输出神经元数，偏置数量等于输出神经元数。FC 层擅长捕获全局特征，但不擅长局部特征；后续将使用卷积层解决这一问题。

### II.1.b Backpropagation / 反向传播

**Tip:** The denominator is always a function, and the denominator is the input to that function. For example, for $y=\operatorname{ReLU}(xw+b)$, it is clearer to write:

**提示：**分母总是一个函数，且分母是该函数的输入。例如，对 $y=\operatorname{ReLU}(xw+b)$，更清晰的写法是：

$$\frac{\partial L}{\partial x}=\frac{\partial L}{\partial y}\frac{\partial\operatorname{ReLU}(z)}{\partial z}\frac{\partial(xw+b)}{\partial x},$$

where $z=xw+b$.

其中 $z=xw+b$。

Assume the weight notation $w_{l,i,o}$, where $l$, $i$, and $o$ are the layer, input-neuron, and output-neuron indices. To differentiate the weight $w_{1,1,1}$ with respect to a scalar loss $L$:

设权重记号为 $w_{l,i,o}$，其中 $l$、$i$、$o$ 分别是层、输入神经元和输出神经元索引。要计算权重 $w_{1,1,1}$ 关于标量损失 $L$ 的导数：

**Forward pass / 前向传播**

$$H=XW_1+b_1,$$

$$\hat{Y}=HW_2+b_2,$$

$$L=\operatorname{Loss}(\hat{Y}).$$

For simplicity, assume there is no activation. The backward pass uses the chain rule:

为简化起见，假设没有激活函数。反向传播使用链式法则：

$$\frac{\partial L}{\partial w_{1,1,1}}=
\frac{\partial L}{\partial\hat{Y}}
\frac{\partial(HW_2+b_2)}{\partial H}
\frac{\partial(XW_1+b_1)}{\partial w_{1,1,1}}.$$

Written element-wise:

逐元素写为：

$$\frac{\partial L}{\partial w_{1,1,1}}=
\sum_{j=1}^{2}\sum_{i=1}^{4}
\frac{\partial L}{\partial\hat{y}_{j}}
\frac{\partial\hat{y}_{j}}{\partial h_i}
\frac{\partial h_i}{\partial w_{1,1,1}}.$$

For an affine layer, the gradients of the variables with respect to scalar loss $L$ are:

对于仿射层，相对于标量损失 $L$，各变量梯度为：

$$\frac{\partial L}{\partial X}=\frac{\partial L}{\partial Y}W^\mathsf{T},$$

$$\frac{\partial L}{\partial W}=X^\mathsf{T}\frac{\partial L}{\partial Y},$$

$$\frac{\partial L}{\partial b}=\mathbf{1}_N^\mathsf{T}\frac{\partial L}{\partial Y}.$$

Here $L\in\mathbb{R}$ and $Y\in\mathbb{R}^{N\times M}$. Detailed derivations are given in Chapter VII.

这里 $L\in\mathbb{R}$，$Y\in\mathbb{R}^{N\times M}$。详细推导见第 VII 章。

## II.2 Activation functions / 激活函数

The main computational power of a neural network comes from linear layers containing learnable weights. Linear functions alone cannot learn complex patterns, so nonlinear activation functions are applied to linear-layer outputs. These functions make neural networks universal function approximators and allow them to learn patterns and relevant features in real-world data.

神经网络的主要计算能力来自包含可学习权重的线性层。但仅靠线性函数无法学习复杂模式，因此在其输出上应用非线性 activation functions（激活函数）。激活函数使神经网络成为 universal function approximator（通用函数逼近器），能够学习真实世界数据中的模式和相关特征。

### II.2.a Terms / 术语

- **Activation map / feature map:** The output of a linear layer after an activation function; a tensor representing features learned from the previous layer.

  **激活图 / 特征图：**线性层输出经过激活函数后的结果，是表示上一层所学习特征的张量。

- **Features:** What a group of individual numbers represents together. A single neuron value has meaning only in the context of neighboring neurons or all neurons in the layer, depending on whether the layer is convolutional or affine.

  **特征：**一组数值共同表示的内容。单个神经元的数值只有结合邻近神经元或整层神经元才有意义，具体取决于该层是卷积层还是仿射层。

- **Zero-centered:** An activation is zero-centered if its output can be both positive and negative. Its mean need not be exactly zero; Leaky ReLU is an example. A non-zero-centered activation can introduce bias and less optimal step directions because all gradients may have the same sign. Whether a zigzag effect occurs also depends on the loss function.

  **零中心：**如果激活函数输出既可能为正也可能为负，就称其 zero-centered（零中心）。其均值不一定恰好为 0，Leaky ReLU 就是例子。非零中心激活可能给网络引入偏置，并导致不理想的更新方向，因为梯度可能全为同号；是否出现“之字形”更新还取决于损失函数。

For the network

对于网络

$$Y_1=XW_1+b_1,\quad Z_1=\sigma(Y_1),\quad Y_2=Z_1W_2+b_2,\quad Z_2=\sigma(Y_2),\quad L(Z_2)=l\in\mathbb{R},$$

the MAE and MSE losses have both positive and negative slopes, whereas negative log loss (CE/BCE) has only a negative slope over its effective range $[0,1]$. Since $Z_1$ is nonnegative for sigmoid, the gradient with respect to $W_2$ can have one direction:

MAE 和 MSE 损失都有正、负斜率，而在有效范围 $[0,1]$ 内，负对数损失（CE/BCE）只有负斜率。由于 sigmoid 的 $Z_1$ 非负，关于 $W_2$ 的梯度可能始终朝同一方向：

$$\frac{\partial l}{\partial W_2}=Z_1^\mathsf{T}\left(Z_2(1-Z_2)\odot\frac{\partial l}{\partial Z_2}\right).$$

### II.2.b Sigmoid / Sigmoid 函数

The sigmoid function is

Sigmoid 函数为

$$\sigma:\mathbb{R}\to[0,1],\qquad \sigma(x)=\frac{1}{1+e^{-x}}.$$

**Main features / 主要特征**

- It is a scalar function applied element-wise to tensor-like input.

  它是标量函数，以逐元素方式作用于张量输入。

- It maps input to $[0,1]$, so the output can be interpreted as the probability of belonging to a class.

  它把输入映射到 $[0,1]$，因此输出可解释为属于某类别的概率。

- It is differentiable and has the derivative

  它可微，导数为

  $$\frac{\partial\sigma(x)}{\partial x}=\sigma(x)(1-\sigma(x)).$$

  The derivative is independent of the raw input once the sigmoid value is known.

  只要知道 sigmoid 值，就不需要额外保留原始输入来计算导数。

- It is commonly used for binary classification, making logits probability-like for binary cross-entropy.

  它常用于二分类，将 logits 变成类似概率的值，再配合 binary cross-entropy（BCE，二元交叉熵）。

**Drawbacks / 缺点**

- Sigmoid saturates for very large or very small inputs. Its effective range is roughly $[-3.5,3.5]$; outside this range the gradient is close to zero.

  对于很大或很小的输入，sigmoid 会饱和。其有效范围大致为 $[-3.5,3.5]$；超出后梯度接近 0。

- The maximum gradient occurs at $x=0$: $\sigma(0)=0.5$ and $\sigma'(0)=0.25$, which is small and can slow learning.

  最大梯度出现在 $x=0$：$\sigma(0)=0.5$，$\sigma'(0)=0.25$。这个最大值仍然较小，可能减慢学习。

- It is not zero-centered.

  它不是零中心的。

### II.2.c Hyperbolic Tangent - Tanh / 双曲正切 - Tanh

The hyperbolic tangent is

双曲正切函数为

$$\tanh:\mathbb{R}\to[-1,1],\qquad \tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}.$$

It is applied element-wise, maps to $[-1,1]$, and is zero-centered. Its derivative is

它逐元素作用，将输入映射到 $[-1,1]$，并且是零中心的。其导数为

$$\frac{\partial\tanh(x)}{\partial x}=1-\tanh^2(x).$$

At $x=0$, $\tanh(0)=0$ and $\tanh'(0)=1$, giving a larger maximum gradient than sigmoid. Tanh can also be written as

在 $x=0$ 时，$\tanh(0)=0$，$\tanh'(0)=1$，最大梯度大于 sigmoid。Tanh 也可以写成

$$\tanh(x)=2\sigma(2x)-1.$$

**Drawback / 缺点：** Tanh saturates for large positive or negative inputs. Its effective range is roughly $[-2,2]$, so gradients outside that range are close to zero.

**缺点：**当输入很大或很小时，Tanh 会饱和。其有效范围大致为 $[-2,2]$，因此超出后梯度接近 0。

### II.2.d Rectified Linear Unit - ReLU / 修正线性单元 - ReLU

The ReLU function is

ReLU 函数为

$$\operatorname{ReLU}:\mathbb{R}\to[0,\infty),\qquad \operatorname{ReLU}(x)=\max(0,x).$$

It is scalar, element-wise, simple, computationally efficient, nonlinear, and has derivative

它是标量函数，以逐元素方式作用，简单、计算高效、非线性，其导数为

$$\frac{\partial\operatorname{ReLU}(x)}{\partial x}=\begin{cases}0,&x\le 0,\\1,&x>0.\end{cases}$$

It saturates for negative values but has a full-magnitude gradient for positive values. It is not continuous in the derivative at $x=0$.

它在负值区域饱和，但在正值区域保持满幅度梯度；在 $x=0$ 处不可微（导数不连续）。

**Drawbacks / 缺点**

- For negative inputs, the gradient is zero and incoming weights are not updated during backpropagation. This is the **dying ReLU** problem.
- It is not zero-centered.

对于负输入，梯度为 0，反向传播时通向这些神经元的权重不会更新，这就是 **dying ReLU（ReLU 神经元死亡）**问题；此外 ReLU 不是零中心的。

Modern alternatives include GELU, ELU, and Leaky ReLU.

现代替代函数包括 GELU、ELU 和 Leaky ReLU。

### II.2.e The vanishing gradient vs. the dying ReLU problems / 梯度消失与 ReLU 神经元死亡

These two terms are often confused.

这两个术语经常被混淆。

1. **Vanishing gradient:** Some activation functions produce very small gradients for certain inputs. In a deep network, multiplying these small derivatives through many layers makes gradients shrink exponentially. Weights in shallow layers, closer to the input, are updated much less than weights in deep layers, or not at all.

   **梯度消失：**某些激活函数在特定输入下会产生很小的梯度。在深层网络中，这些小导数经过多层相乘后会指数级缩小。靠近输入的浅层权重更新远少于靠近输出的深层权重，甚至完全不更新。

2. **Dying ReLU:** ReLU has zero gradient for negative input, so a neuron is not activated and does not contribute to learning for that iteration. In rare cases, many neurons can become dead and the network may stop learning.

   **Dying ReLU：**ReLU 对负输入的梯度为 0，因此某个神经元在该次迭代中不被激活，也不参与学习。极少数情况下，大量神经元可能死亡，网络会无法学习。

3. **Difference:** Vanishing gradient is a gradual problem that usually occurs in very deep networks and depends on the activation functions. Dying ReLU is an immediate issue affecting a training step or neuron activity. They may occur together or independently.

   **区别：**梯度消失是通常发生在深层网络中的渐进问题，与激活函数有关；dying ReLU 是直接影响某次训练或某些神经元活动的问题。两者可能同时发生，也可能独立发生。

**How to deal with them / 应对方法**

- For vanishing gradients: use activations with full-magnitude gradients in their effective range, such as ReLU variants; use batch or layer normalization; use skip/residual connections; clip gradients; and use initialization such as Xavier initialization.

  对于梯度消失：使用有效范围内具有满幅度梯度的激活函数（如 ReLU 变体）；使用 batch normalization 或 layer normalization；使用 skip/residual connection；进行梯度裁剪；使用 Xavier initialization 等初始化方法。

- For dying ReLU: use Leaky ReLU, Parametric ReLU, or ELU; use Kaiming/He initialization designed for ReLU.

  对于 dying ReLU：使用 Leaky ReLU、Parametric ReLU 或 ELU；使用为 ReLU 设计的 Kaiming/He initialization。

### II.2.f Leaky ReLU / Leaky ReLU

$$\operatorname{LeakyReLU}(x)=\max(\alpha x,x),\qquad \alpha\in\mathbb{R}.$$

The parameter $\alpha$ is fixed after being set and was originally often $0.1$; in practice it is usually a small positive value such as $0.01$. The function is element-wise, nonlinear, efficient, and has derivative

参数 $\alpha$ 设定后固定，早期常取 $0.1$；实践中通常取小的正值，如 $0.01$。该函数逐元素作用、非线性且高效，其导数为

$$\frac{\partial\operatorname{LeakyReLU}(x)}{\partial x}=\begin{cases}\alpha,&x\le0,\\1,&x>0.\end{cases}$$

It is zero-centered in the sense used in the notes and solves dying ReLU by retaining a nonzero negative-side gradient. Drawbacks: it is not differentiable at $x=0$, introduces a hyperparameter, and is slightly more expensive than ReLU.

按讲义所用意义，它具有零中心性质，并通过保留负值侧的非零梯度解决 dying ReLU。缺点是：在 $x=0$ 处不可微，引入需要调节的超参数，而且比 ReLU 略昂贵。

### II.2.g Parametric ReLU / Parametric ReLU

$$\operatorname{PReLU}(x)=\max(\alpha x,x).$$

Unlike Leaky ReLU, $\alpha$ is learnable and changes through backpropagation, so the network can learn an optimal value for each layer. Its derivative is

与 Leaky ReLU 不同，$\alpha$ 是可学习参数，会通过反向传播更新，因此网络可以为每层学习合适的值。其导数为

$$\frac{\partial\operatorname{PReLU}(x)}{\partial x}=\begin{cases}\alpha,&x\le0,\\1,&x>0.\end{cases}$$

It solves dying ReLU and may be zero-centered depending on learned $\alpha$. It is not differentiable at $x=0$ and is slightly more expensive than ReLU.

它能解决 dying ReLU，并且是否零中心取决于学习到的 $\alpha$。它在 $x=0$ 处不可微，计算成本略高于 ReLU。

### II.2.h Exponential Linear Unit - ELU / 指数线性单元 - ELU

$$\operatorname{ELU}(x)=\begin{cases}x,&x\ge0,\\\alpha(e^x-1),&x<0.\end{cases}$$

Its derivative is

其导数为

$$\frac{\partial\operatorname{ELU}(x)}{\partial x}=\begin{cases}1,&x\ge0,\\\alpha e^x,&x<0.\end{cases}$$

ELU is element-wise, nonlinear, relatively efficient, zero-centered, and solves dying ReLU. It introduces a hyperparameter $\alpha$ and costs slightly more than ReLU. It is differentiable at $x=0$ for any $\alpha$; choosing $\alpha=1$ gives a smooth gradient transition.

ELU 逐元素作用、非线性、相对高效、零中心，并能解决 dying ReLU。它引入超参数 $\alpha$，成本略高于 ReLU。在任意 $\alpha$ 下它在 $x=0$ 处可微；取 $\alpha=1$ 时梯度过渡平滑。

### II.2.i MaxOut / MaxOut

$$\operatorname{MaxOut}(x)=\max(w_1^\mathsf{T}x+b_1,w_2^\mathsf{T}x+b_2).$$

Its derivative is whichever weight vector corresponds to the larger affine value:

其导数取决于较大的仿射值所对应的权重向量：

$$\frac{\partial\operatorname{MaxOut}(x)}{\partial x}=\begin{cases}w_1,&w_1^\mathsf{T}x+b_1>w_2^\mathsf{T}x+b_2,\\w_2,&w_1^\mathsf{T}x+b_1<w_2^\mathsf{T}x+b_2.\end{cases}$$

Each MaxOut layer requires roughly twice as many parameters as a ReLU layer, so it is more expensive and rarely used.

每个 MaxOut 层大约需要 ReLU 层两倍的参数，因此成本更高，通常很少使用。

### II.2.j Softmax / Softmax

For a $K$-dimensional input, Softmax is

对于 $K$ 维输入，Softmax 为

$$\operatorname{Softmax}(x)_i=\frac{e^{x_i}}{\sum_{j=1}^{K}e^{x_j}}.$$

It is usually used in special situations rather than as a regular activation: for example, to interpret logits as probabilities in multiclass classification or to sharpen attention weights in Transformers. It maps values to $[0,1]$, magnifies differences, and is differentiable:

它通常用于特殊场景，而不是作为普通激活函数：例如在多分类中将 logits 解释为概率，或增强 Transformer 中的 attention 权重。它将值映射到 $[0,1]$、放大差异，并且可微：

$$\frac{\partial\operatorname{Softmax}(x)_i}{\partial x_j}=\operatorname{Softmax}(x)_i(\delta_{ij}-\operatorname{Softmax}(x)_j),$$

where $\delta_{ij}=1$ if $i=j$ and $0$ otherwise. To avoid numerical instability, subtract the maximum input value:

其中当 $i=j$ 时 $\delta_{ij}=1$，否则为 0。为避免数值不稳定，通常减去输入的最大值：

$$\operatorname{Softmax}(x)_i=\frac{e^{x_i-\max(x)}}{\sum_{j=1}^{K}e^{x_j-\max(x)}}.$$

## II.3 Loss functions / 损失函数

Loss functions define the training goal of a neural network. They guide weight updates and must be chosen for the task. Several loss functions may be combined; additional terms are often called regularization terms. The training process minimizes the loss on the training set. Performance on unseen data is a byproduct and requires preventing overfitting, where the model memorizes training-specific features instead of general features.

损失函数定义神经网络的训练目标，指导权重更新，必须根据任务谨慎选择。可以组合多个损失函数，其中附加项常称为 regularization terms（正则化项）。训练过程最小化训练集上的损失；未见数据上的表现是副产品，需要防止 overfitting，即模型记住训练集特有特征而不是学习一般特征。

**Notes / 注意事项**

- The loss function must be scalar: $L:\mathbb{R}^{N}\times\mathbb{R}^{N}\to\mathbb{R}$. This lets us compute gradients for individual scalar weights without explicitly computing Jacobians.

  损失函数必须输出标量：$L:\mathbb{R}^{N}\times\mathbb{R}^{N}\to\mathbb{R}$。这样可以对单个标量权重求梯度，而不必显式计算 Jacobian。

- The loss is differentiable at least locally, as with MAE.

  损失至少应局部可微，MAE 是典型例子。

- Always divide by $N$, the number of residuals, so loss magnitude is independent of the number of compared values. In semantic segmentation, $N$ is the total number of pixels in all batch images, not necessarily the number of images. Without division, gradients can become too large and explode.

  总是除以 residual（残差）数量 $N$，使损失大小不依赖于比较值的数量。语义分割中，$N$ 是 batch 中所有图像的像素总数，不一定是图像数量。不除以 $N$ 会使梯度过大并导致爆炸。

- The course avoids the ambiguous term “cost function” and uses “loss function”.

  由于 “cost function” 一词定义含混，本课程统一使用 “loss function”。

### II.3.a Classification loss functions / 分类损失函数

#### Binary Cross-Entropy - BCE / 二元交叉熵

$$L_{\mathrm{BCE}}(y,\hat{y})=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)\right].$$

Here $y_i$ is the true label and $\hat{y}_i$ the predicted probability of class 1. The predicted probability must not be exactly 0 or 1 because $\log(0)$ is undefined; clip it to $[\epsilon,1-\epsilon]$.

其中 $y_i$ 是真实标签，$\hat{y}_i$ 是属于类别 1 的预测概率。由于 $\log(0)$ 无定义，$\hat{y}_i$ 不能恰好为 0 或 1；可将其裁剪到 $[\epsilon,1-\epsilon]$。

#### Categorical Cross-Entropy - CE / 分类交叉熵

$$L_{\mathrm{CE}}(y,\hat{y})=-\frac{1}{R}\sum_{i=1}^{R}\sum_{j=1}^{C}y_{ij}\log(\hat{y}_{ij})=-\frac{1}{R}\sum_{i=1}^{R}\log(\hat{y}_{i,c_i}).$$

Here $y_{ij}$ is an indicator equal to 1 if sample $i$ belongs to class $j$, and $\hat{y}_{ij}$ is the predicted probability. $R$ is the number of residuals, such as instances or pixels. One-hot encoding represents the true class by a vector of length $C$ containing one 1 and zeros elsewhere.

其中若样本 $i$ 属于类别 $j$，则 $y_{ij}=1$，否则为 0；$\hat{y}_{ij}$ 是预测概率。$R$ 是残差数量，例如样本数或像素数。one-hot encoding 用长度为 $C$ 的向量表示真实类别，其中只有真实类别位置为 1，其余为 0。

### II.3.b Regression loss functions / 回归损失函数

#### Mean Squared Error - MSE / 均方误差

$$L_{\mathrm{MSE}}(y,\hat{y})=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2.$$

MSE is also called the $L_2$ loss. It measures Euclidean distance using the average squared residual. It is sensitive to outliers because large residuals receive disproportionately larger weights.

MSE 也称 $L_2$ 损失，通过残差平方的平均值衡量 Euclidean distance（欧氏距离）。它对异常值敏感，因为较大残差会获得不成比例的更大权重。

#### Mean Absolute Error - MAE / 平均绝对误差

$$L_{\mathrm{MAE}}(y,\hat{y})=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat{y}_i|.$$

MAE is also called the $L_1$ loss. It measures Manhattan distance using the average absolute residual and is less sensitive to outliers because all residuals receive equal weight. It is not differentiable at zero, which can cause a small numerical issue, but it is locally differentiable almost everywhere and remains usable.

MAE 也称 $L_1$ 损失，通过绝对残差平均值衡量 Manhattan distance（曼哈顿距离）。它对异常值不那么敏感，因为残差权重相同。它在 0 处不可微，可能带来轻微数值问题，但几乎处处局部可微，仍然可以使用。

## II.4 Linear Regression / 线性回归

Linear regression models the relationship between variables with a linear function:

线性回归用线性函数建模变量之间的关系：

$$Y=XW+b.$$

The goal is to find the best-fitting line or hyperplane. The least-squares objective is

目标是找到最拟合数据的直线或超平面。最小二乘目标为

$$L(y_i\mid x_i,w)=\frac{1}{N}\sum_{i=1}^{N}\left(y_i-(w\cdot x_i+b)\right)^2.$$

When all data fits in memory, a closed-form solution is

当所有数据都能载入内存时，可以使用闭式解

$$W=(X^\mathsf{T}X)^{-1}X^\mathsf{T}Y.$$

For very large data, iterative methods such as gradient descent are used instead.

面对超大数据集时，通常使用 gradient descent（梯度下降）等迭代方法。

## II.5 Logistic Regression / 逻辑回归

A minimal neural network consisting of one linear layer followed by sigmoid can solve binary classification. The sigmoid maps logits to probabilities:

一个由线性层和 sigmoid 组成的最小神经网络即可处理二分类。Sigmoid 将 logits 映射为概率：

$$\hat{y}=\sigma(f(x))=\frac{1}{1+e^{-f(x)}}.$$

The BCE loss is

BCE 损失为

$$L_{\mathrm{BCE}}(y,\hat{y})=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)\right].$$

Using threshold $t$, the discrete class is

给定阈值 $t$，离散类别为

$$c_i=\begin{cases}1,&\sigma(f(x_i))\ge t,\\0,&\sigma(f(x_i))<t.\end{cases}$$

## II.6 Complete Schematic of a Fully Connected Neural Network / 完整全连接神经网络示意

Combine fully connected layers, activation functions, loss, and backpropagation. The example uses two input neurons, one hidden layer with ReLU, and one output neuron; MSE is the loss and gradient descent updates weights and biases.

将全连接层、激活函数、损失和反向传播组合起来。示例使用两个输入神经元、一个带 ReLU 的隐藏层和一个输出神经元；使用 MSE 作为损失，并用 gradient descent 更新权重与偏置。

Sample values:

示例初始值：

$$x_1=1,\;x_2=2,\;W_{x_1,h_1}=0.1,\;W_{x_2,h_1}=0.2,\;W_{x_1,h_2}=0.3,\;W_{x_2,h_2}=0.4,$$

$$W_{x_1,h_3}=0.5,\;W_{x_2,h_3}=0.6,\;b_{h_1}=0.1,\;b_{h_2}=0.2,\;b_{h_3}=0.3,$$

$$W_{a_1,o}=0.7,\;W_{a_2,o}=0.8,\;W_{a_3,o}=0.9,\;b_o=0.1,\;\text{target}=3.2,\;\text{lr}=0.1.$$

Updated values:

更新后的值：

$$W_{x_1,h_1}=0.09,\;W_{x_2,h_1}=0.18,\;W_{x_1,h_2}=0.29,\;W_{x_2,h_2}=0.37,$$

$$W_{x_1,h_3}=0.49,\;W_{x_2,h_3}=0.57,\;b_{h_1}=0.09,\;b_{h_2}=0.19,\;b_{h_3}=0.29,$$

$$W_{a_1,o}=0.69,\;W_{a_2,o}=0.78,\;W_{a_3,o}=0.87,\;b_o=0.08.$$

## II.7 Questions / 题目

1. **Linear regression:**
   - Given 5 billion points with 100 features each, is it feasible to find the optimum without a neural network? Explain.
   - How can a linear problem using only affine layers be transformed into a classification problem?

   **线性回归：**给定 50 亿个、每个含 100 个特征的点，不使用神经网络是否可行？为什么？如何将只含仿射层的线性问题变为分类问题？
2. **Fully connected layers:**
   - Given $Y=XW+ZR+T+A$, with $X,Z\in\mathbb{R}^{N\times D}$, $W,R\in\mathbb{R}^{D\times M}$, $T,A\in\mathbb{R}^{N\times M}$, and $L=\sum_{i=1}^{N}\sum_{j=1}^{M}y_{ij}$, find $\partial L/\partial Z$ and $\partial L/\partial A$.
   - Given images of shape $(8\times3\times8\times8)$, how can they be processed by an FC layer? What is $W$ for logistic regression with BCE?
   - For the same images and an FCN detecting eyes, give two disadvantages.
   - Show that two affine layers can be represented as a single affine layer.

   **全连接层：**给定 $Y=XW+ZR+T+A$ 及上述损失，求 $\partial L/\partial Z$ 和 $\partial L/\partial A$。给定形状为 $(8\times3\times8\times8)$ 的图像，如何输入 FC 层？逻辑回归配 BCE 时 $W$ 的形状是什么？用 FCN 检测眼睛有哪两个缺点？证明两层仿射层可合并为单个仿射层。
3. **Activation functions:**
   - What is their purpose?
   - Give two advantages of Tanh over sigmoid.
   - Explain vanishing gradients and one solution.
   - Why is sigmoid still used on final logits?
   - What property is lost if Leaky ReLU uses $\alpha<0$?
   - Show that $\operatorname{Softmax}(x-\max(x))_i=\operatorname{Softmax}(x)_i$.

   **激活函数：**作用是什么？Tanh 相比 sigmoid 有哪两个优势？解释梯度消失及一种解决方法。既然 sigmoid 可能造成梯度消失，为什么仍用于最后一层 logits？当 Leaky ReLU 取 $\alpha<0$ 时失去什么性质？证明减去最大 logit 不改变 Softmax 输出。
4. **Loss functions:**
   - Which property lets us perform backpropagation without computing Jacobians?
   - For images of shape $(4\times3\times8\times8)$ with MSE, what is $N$?
   - For depth estimation with many small residuals and a few very large ones, which is better among MAE, MSE, BCE, CE, and why?
   - What causes numerical instability in BCE and CE, and how can it be solved?
   - Why can MAE be used despite not being differentiable at zero?
   - If logits are above 1000 while targets are in $[0,1]$ and MSE is used, what optimization problem is expected?
   - For 100-class CE, what loss is expected after the first iteration and why?
   - In BCE, how many output neurons are used and why multiply by $-1$?
   - Why is $-1$ not multiplied in MSE or MAE?
   - With four classes and CE, what loss is expected after the first iteration?

   **损失函数：**哪一性质使我们无需计算 Jacobian 就能反向传播？图像形状为 $(4\times3\times8\times8)$ 时 MSE 的 $N$ 是多少？深度估计中若大多数残差很小、少数很大，四种损失中应选哪一种？BCE/CE 的数值不稳定原因及解决方法是什么？为什么 MAE 在 0 处不可微仍可用？其他问题同上。

## II.8 Answers / 参考答案

1. **Linear regression:**
   - No. The closed-form solution would require loading and inverting a matrix with approximately $5\times10^9\times100$ entries, which is infeasible. Use iterative minibatch training.
   - Add a sigmoid at the end and use a cross-entropy loss.

   **线性回归：**不可行。闭式解需要加载并求逆一个规模约为 $5\times10^9\times100$ 的矩阵，无法承受；应采用基于 mini-batch 的迭代训练。在线性网络末尾加 sigmoid，并使用交叉熵损失即可转为分类问题。

2. **Fully connected layers:**
   - $\displaystyle \frac{\partial L}{\partial Z}=\frac{\partial L}{\partial Y}R^\mathsf{T}$ and $\displaystyle \frac{\partial L}{\partial A}=\mathbf{1}_{N\times M}\odot\frac{\partial L}{\partial Y}$, where $\odot$ is element-wise multiplication.
   - Flatten each image to $3\times8\times8=192$ values, so $X$ has shape $(8,192)$ and, for one logistic output, $W$ has shape $(192,1)$.
   - FC layers extract global rather than local features, while eye detection needs local features; the resolution may be too small to preserve fine details.
   - $$Y=(XW_1+B_1)W_2+B_2=X(W_1W_2)+(B_1W_2+B_2),$$ which is one affine layer.

   **全连接层：**梯度为 $\partial L/\partial Z=(\partial L/\partial Y)R^\mathsf{T}$，$\partial L/\partial A=\mathbf{1}_{N\times M}\odot(\partial L/\partial Y)$。图像展平为 192 维，$X$ 为 $(8,192)$，逻辑回归单输出时 $W$ 为 $(192,1)$。FC 层只提取全局特征而眼睛检测需要局部特征；低分辨率还会缺少细节。两层仿射可按上式合并。

3. **Activation functions:**
   - They introduce nonlinearity and allow the network to learn complex patterns.
   - Tanh is zero-centered and has a larger maximum gradient.
   - Vanishing gradients shrink exponentially as derivatives are multiplied through deep layers. Skip connections provide a gradient highway.
   - Sigmoid maps final logits to $[0,1]$, which is useful as a binary-class probability.
   - For $\alpha<0$, Leaky ReLU loses its zero-centered property in the sense of the notes.
   - $$\operatorname{Softmax}(x-\max(x))_i=\frac{e^{x_i-\max(x)}}{\sum_j e^{x_j-\max(x)}}=\frac{e^{x_i}}{\sum_j e^{x_j}}=\operatorname{Softmax}(x)_i.$$

   **激活函数：**激活函数引入非线性，使网络能学习复杂模式。Tanh 零中心且最大梯度更大。梯度消失是深层链式相乘导致的指数缩小，skip connection 可提供梯度高速通道。Sigmoid 将最终 logits 映射到 $[0,1]$，适合二分类概率。$\alpha<0$ 时会失去讲义中所述的零中心性质；Softmax 的平移不变性如上式所示。

4. **Loss functions:**
   - The loss is scalar, $L:\mathbb{R}^{N}\times\mathbb{R}^{M}\to\mathbb{R}$, and network variables are scalars assembled into tensors; we ultimately differentiate with respect to one scalar variable.
   - $N=4\times3\times8\times8=768$.
   - MAE is preferable because it is less sensitive to outliers.
   - BCE and CE can evaluate $\log(0)$; clip probabilities to $[\epsilon,1-\epsilon]$.
   - MAE is locally differentiable almost everywhere, so the single nondifferentiable point is acceptable.
   - Huge gradients are expected, causing exploding gradients and divergence.
   - For 100 classes, the expected initial loss is $-\log(1/100)\approx4.6$.
   - BCE uses one output neuron for binary classification and multiplies by $-1$ to make the loss nonnegative.
   - MSE and MAE are already nonnegative, so no additional $-1$ is needed.
   - For four classes, the expected loss is $-\ln(0.25)$.

   **损失函数：**损失是标量，网络变量虽组装成张量但最终对单个标量求导，因此无需显式 Jacobian。图像残差数为 $768$。异常值很多时 MAE 更合适。BCE/CE 的问题是可能计算 $\log(0)$，应裁剪概率。MAE 几乎处处局部可微。大于 1000 的 logits 配合 MSE 会造成巨大梯度、梯度爆炸和发散。100 类的初始期望损失为 $-\log(0.01)\approx4.6$；四类为 $-\ln(0.25)$。BCE 二分类只需一个输出神经元，并乘 $-1$ 使损失非负。

---

# III Convolutions / 卷积

While fully connected layers were the main linear building blocks in early computer vision, convolutional layers offer several advantages:

在早期计算机视觉中，全连接层是主要线性构件；卷积层具有以下优势：

- FC layers extract global features, whereas vision tasks often need meaningful local features. Deeper layers obtain broader context through their receptive fields.

  FC 层提取全局特征，而视觉任务通常需要有意义的局部特征。更深层通过扩大感受野获得更广的上下文。

- FC layers have a fixed input size, while convolutions can process different input sizes because they operate on local neighborhoods.

  FC 层要求固定输入尺寸，而卷积作用于局部邻域，因此可以处理不同输入尺寸。

- Convolutions are still linear operations.

  卷积仍然是线性操作。

- Convolutions are efficient in parameters and computation.

  卷积在参数量和计算量方面都更高效。

- Convolutions are translation equivariant. Invariance means the output stays the same when the input changes; equivariance means the output changes in the same way as the input. Thus, translating an input translates the output. Convolutions can find the same object at different image locations, although they are not generally rotation invariant.

  卷积具有 translation equivariance（平移等变性）。Invariant（不变性）表示输入变化而输出不变；equivariant（等变性）表示输出以相同方式变化。因此输入平移时输出也平移。卷积能在图像不同位置找到同一物体，但通常不具有旋转不变性。

## III.1 Definition / 定义

A standard convolution has three key hyperparameters:

标准卷积有三个关键超参数：

1. **Kernel size $k$:** the height $k_h$ and width $k_w$ of the window. Usually $k_h=k_w=k$, often an odd number so the window has a center pixel.

   **核大小 $k$：**窗口的高 $k_h$ 和宽 $k_w$。通常 $k_h=k_w=k$，并常取奇数以便拥有中心像素。
2. **Stride $s$:** how far the window center moves to the right or down at each step.

   **步幅 $s$：**窗口中心每一步向右或向下移动的像素数。
3. **Padding $p$:** pixels added to the image boundary, usually zeros. Padding can preserve spatial size.

   **填充 $p$：**加在图像边缘的像素，通常为 0。填充可保持空间尺寸。

A convolutional layer consists of filters. Each filter has shape $(C_{\mathrm{in}},k_h,k_w)$, where $C_{\mathrm{in}}$ is the number of input channels. The number of filters is $C_{\mathrm{out}}$, which is the number of output channels. At each location, a filter spans all input channels, multiplies corresponding entries by weights, and sums them:

卷积层由 filters（滤波器）组成。每个滤波器形状为 $(C_{\mathrm{in}},k_h,k_w)$，其中 $C_{\mathrm{in}}$ 是输入通道数。滤波器数量为 $C_{\mathrm{out}}$，也就是输出通道数。在每个位置，滤波器覆盖所有输入通道，将对应元素乘以权重后求和：

$$y_{o,i,j}=\sum_{c=1}^{C_{\mathrm{in}}}\sum_{u=1}^{k_h}\sum_{v=1}^{k_w}x_{c,i+u,j+v}w_{o,c,u,v}.$$

For input height $H_{\mathrm{in}}$ and width $W_{\mathrm{in}}$, the output dimensions are

当输入高宽为 $H_{\mathrm{in}}$ 和 $W_{\mathrm{in}}$ 时，输出尺寸为

$$H_{\mathrm{out}}=\left\lfloor\frac{H_{\mathrm{in}}+2p-k_h}{s}\right\rfloor+1,$$

$$W_{\mathrm{out}}=\left\lfloor\frac{W_{\mathrm{in}}+2p-k_w}{s}\right\rfloor+1.$$

The output tensor has shape $(C_{\mathrm{out}},H_{\mathrm{out}},W_{\mathrm{out}})$. A window that does not fit is dropped.

输出张量形状为 $(C_{\mathrm{out}},H_{\mathrm{out}},W_{\mathrm{out}})$。无法完整落入输入的窗口会被舍弃。

**Popular parameter triples / 常见参数组合：**

- $k=1,s=1,p=0$: point-wise convolution; it processes one pixel across channels and preserves spatial dimensions.
- $k=3,s=1,p=1$: the most common choice; it uses a small neighborhood and preserves spatial size.
- $k=3,s=2,p=1$: doubles the stride and approximately halves spatial size.
- $k=7,s=4,p=3$: quadruples the stride and produces roughly one-quarter the spatial size.

- $k=1,s=1,p=0$：point-wise convolution（逐点卷积），跨通道处理单个像素并保持空间尺寸。
- $k=3,s=1,p=1$：最常见组合，使用小邻域并保持空间尺寸。
- $k=3,s=2,p=1$：步幅变为 2，空间尺寸约减半。
- $k=7,s=4,p=3$：步幅为 4，空间尺寸约变为四分之一。

## III.2 Unique Convolutional Layers / 特殊卷积层

### III.2.a MaxPooling / 最大池化

Max-pooling operates channel-wise; its kernel depth is 1, unlike a standard convolution whose kernel spans the input depth. It returns the maximum value in each window. It usually reduces spatial size without additional parameters while introducing nonlinearity. The common choice is $k=2,s=2,p=0$.

Max-pooling（最大池化）按通道操作，核深度为 1；普通卷积核则覆盖输入深度。它返回窗口中的最大值，通常在不增加参数的情况下减小空间尺寸，并引入非线性。常见配置为 $k=2,s=2,p=0$。

**Gradient note:** Only entries holding the maximum in a window receive gradient 1; the rest receive 0.

**梯度注意：**窗口中取得最大值的元素（若有多个则为这些元素）得到梯度 1，其余元素梯度为 0。

### III.2.b Average pooling / 平均池化

Average pooling returns the average of all entries in the window rather than the maximum. It is linear, introduces no nonlinearity, has no additional parameters, and is normally used to reduce spatial size.

Average pooling（平均池化）返回窗口内所有元素的平均值，而不是最大值。它是线性操作，不引入非线性，也不含额外参数，通常用于缩小空间尺寸。

### III.2.c Point-wise convolutions / 逐点卷积

A $1\times1$ convolution is a special convolution usually used to reduce the number of channels while preserving spatial size. In an Inception layer it reduces channels before expensive $3\times3$ or $5\times5$ convolutions, dramatically reducing parameters and computations.

$1\times1$ 卷积是特殊卷积，通常用于减少通道数并保持空间尺寸。在 Inception 层中，它先减少通道，再进行昂贵的 $3\times3$ 或 $5\times5$ 卷积，从而大幅降低参数量和计算量。

It does not extract spatial features because it has no spatial neighborhood; its receptive field is the same as the previous layer. A $1\times1$ convolution alone does not add nonlinearity, although a nonlinear activation can follow it.

它没有空间邻域，因此不提取空间特征，其感受野与前一层相同。单独的 $1\times1$ 卷积不会增加非线性，但其后可以接非线性激活函数。

### III.2.d Depth-wise convolutions / 深度卷积

Depth-wise convolution uses a separate kernel of depth 1 for each input channel. It is common in modern visual-transformer architectures.

Depth-wise convolution（深度卷积）为每个输入通道使用一个深度为 1 的独立卷积核，现代视觉 Transformer 架构中较为常见。

### III.2.e Upsample / 上采样

Upsampling is a linear operation with no additional learnable parameters that increases spatial size, usually using nearest-neighbor, bilinear, or bicubic interpolation.

Upsample（上采样）是增大空间尺寸的线性操作，不引入额外可学习参数，通常使用最近邻、双线性或双三次插值。

### III.2.f Transpose Convolutions / 转置卷积

Unlike upsampling, transposed convolution introduces learnable kernels. It is more capable and task-adaptable but more expensive. It is not the same as a deconvolution layer.

与上采样不同，transpose convolution（转置卷积）引入可学习卷积核，更有能力且可适应任务，但成本更高。它不等同于 deconvolution（反卷积）层。

## III.3 Receptive Fields / 感受野

The receptive field is the number of input pixels that can affect an intermediate pixel in a hidden layer: it is the spatial extent of a convolutional filter's connectivity. A $3\times3$ receptive field means one output pixel is connected to 9 input pixels. Channels are not counted; only spatial context matters.

感受野是网络输入中能够影响隐藏层某个中间像素的像素数量，也就是卷积滤波器连接范围的空间大小。$3\times3$ 感受野表示一个输出像素连接 9 个输入像素。这里不计通道维，只关心空间上下文。

For layer $l$, the receptive field can be computed from the input toward deeper layers:

对第 $l$ 层，应从输入向深层计算感受野：

$$r_l=r_{l-1}+\left(\prod_{i=1}^{l-1}s_i\right)(k_l-1),\qquad l\ge2,$$

where $s_i$ is the stride and $k_l$ the kernel size. For the first layer, $r_1=k_1$.

其中 $s_i$ 是步幅，$k_l$ 是核大小；第一层 $r_1=k_1$。

Example: with two $3\times3$ layers and stride 1,

例：两个 $3\times3$、步幅为 1 的层：

$$r_2=3+1(3-1)=5,\qquad r_3=5+(1\cdot1)(3-1)=7.$$

For fully connected layers, the receptive field is the entire image because every output neuron is connected to every input neuron.

对于全连接层，感受野是整幅图像，因为每个输出神经元都连接到所有输入神经元。

## III.4 Handcrafted Kernels / 手工设计的卷积核

These kernels frequently appear in exams.

这些卷积核经常出现在考试中。

**Edge detection / 边缘检测**

$$\begin{bmatrix}-1&-1&-1\\-1&8&-1\\-1&-1&-1\end{bmatrix}$$

Sobel vertical and horizontal filters:

Sobel 垂直与水平滤波器：

$$\begin{bmatrix}1&0&-1\\2&0&-2\\1&0&-1\end{bmatrix},\qquad
\begin{bmatrix}1&2&1\\0&0&0\\-1&-2&-1\end{bmatrix}.$$

**Blurring / 模糊**

Box mean:

盒式均值：

$$\frac{1}{9}\begin{bmatrix}1&1&1\\1&1&1\\1&1&1\end{bmatrix}.$$

Gaussian blur:

高斯模糊：

$$\frac{1}{16}\begin{bmatrix}1&2&1\\2&4&2\\1&2&1\end{bmatrix}.$$

**Sharpen / 锐化**

$$\begin{bmatrix}0&-1&0\\-1&5&-1\\0&-1&0\end{bmatrix}.$$

## III.5 Questions / 题目

1. How can an FC layer with 5 output neurons be represented by a convolutional layer over images of batch shape $4\times3\times8\times8$? How can it be represented with a $1\times1$ convolution?
2. A $1\times1$ convolution receives 10 channels and outputs 5 channels:
   - What is the shape of the weight matrix?
   - How many parameters does it have?
3. Give two reasons to use a convolution or pooling layer that reduces spatial size.
4. Does reducing spatial size reduce the number of parameters in downstream convolutional layers?
5. Does reducing spatial size reduce the number of parameters in downstream FC layers?
6. State two differences between convolutional and pooling layers.
7. For a fully convolutional model:
   - Can it accept images at twice the original training resolution?
   - Can we expect the same performance?
8. Can pooling be applied without reducing spatial size?
9. With max-pooling $(k=2,s=2,p=0)$ and one maximum per window, what fraction of input pixels receive a live gradient, and what is its value?
10. Give one advantage and one disadvantage of $1\times1$ over $3\times3$ convolution.
11. Why not use handcrafted kernels such as Sobel in deep learning models?
12. In what technique can handcrafted kernels such as Gaussian blur be used?
13. How can an intermediate feature map be reshaped for a Transformer to learn relations between pixels?

**中文：**

1. 如何用卷积层表示对批次形状 $4\times3\times8\times8$ 图像产生 5 个输出神经元的 FC 层？如何用 $1\times1$ 卷积表示？
2. 输入 10 通道、输出 5 通道的 $1\times1$ 卷积，权重形状和参数数量是多少？
3. 使用会减小空间尺寸的卷积或池化层有哪两个原因？
4. 减小空间尺寸会减少后续卷积层的参数量吗？
5. 会减少后续 FC 层的参数量吗？
6. 卷积层和池化层有哪两个区别？其余问题依次对应英文题目。

## III.6 Answers / 参考答案

1. An FC layer sees all neurons of one image. Use a kernel with $k_h=H_{\mathrm{in}}$, $k_w=W_{\mathrm{in}}$, and $k_c=C_{\mathrm{in}}$. Its weight shape is $5\times3\times8\times8$ and output shape $4\times5\times1\times1$. With a $1\times1$ convolution, reshape the input to $4\times(3\cdot8\cdot8)\times1\times1$.

   FC 层使用单张图像的全部神经元。卷积核应覆盖整幅输入图像，权重形状为 $5\times3\times8\times8$，输出形状为 $4\times5\times1\times1$。使用 $1\times1$ 卷积时，可将输入重塑为 $4\times(3\cdot8\cdot8)\times1\times1$。

2. The weights have shape $5\times10\times1\times1$ and the biases shape $1\times5\times1\times1$, for a total of $50+5=55$ parameters.

   权重形状为 $5\times10\times1\times1$，偏置形状为 $1\times5\times1\times1$，总参数量为 $50+5=55$。

3. Reducing spatial size compresses information and encourages feature selection; smaller tensors reduce computation and allow more layers and capacity.

   减小空间尺寸可以压缩信息、促进特征选择；更小的张量减少计算量，使网络能够使用更多层和更大容量。

4. No. As long as spatial dimensions remain larger than the kernel, convolution kernel sizes and parameter counts do not change.

   不会。只要空间尺寸仍大于卷积核，卷积核大小和参数数量就不变。

5. It tends to reduce FC parameters if channel count remains fixed. However, architectures often increase channels while reducing spatial size; if channel count grows enough, FC parameters can increase.

   如果通道数保持不变，空间缩小通常会减少 FC 参数。但许多架构会在缩小空间尺寸的同时增加通道数；若通道增长足够多，FC 参数反而可能增加。

6. Convolution has learnable parameters; pooling does not. Pooling is channel-wise, while standard convolution spans the input depth.

   卷积层有可学习参数，池化层没有；池化按通道独立操作，而普通卷积覆盖输入深度。

7. A fully convolutional network can accept varying input sizes without structural changes, so it can accept double resolution. The same performance is not guaranteed because convolutions are not scale invariant.

   全卷积网络无需改架构即可接收不同尺寸，因此可以接收两倍分辨率；但不能保证性能相同，因为卷积通常不具备尺度不变性。

8. Yes. Use a parameter triple such as $k=3,s=1,p=1$.

   可以。使用 $k=3,s=1,p=1$ 等参数组合即可保持空间尺寸。

9. Each $2\times2$ window has four entries and only one receives gradient 1, so $1/4$ of the entries have a live gradient, with value 1.

   每个 $2\times2$ 窗口含 4 个元素，只有一个获得梯度 1，因此共有 $1/4$ 的元素具有非零梯度，梯度值为 1。

10. A $1\times1$ convolution is cheaper in parameters and computation, but has a smaller receptive field and therefore a narrower scope.

   $1\times1$ 卷积在参数量和计算量上更便宜，但感受野更小，作用范围更窄。

11. Handcrafted kernels are not learnable and cannot adapt to the task.

   手工设计卷积核不可学习，无法适应具体任务。

12. They can be used as initial convolution weights and then updated during training, or in data augmentation.

   可以把它们作为卷积层初始权重，再在训练中更新；也可以用于 data augmentation。

13. Transform $B\times C\times H\times W$ to $B\times H\times W\times C$, then flatten the spatial dimensions to $B\times(HW)\times C$. Each pixel becomes a token vector across channels.

   将 $B\times C\times H\times W$ 变换为 $B\times H\times W\times C$，再把空间维展平为 $B\times(HW)\times C$。这样每个像素跨通道的向量就成为一个 Transformer token。

---

# IV Optimization / 优化

Neural networks solve large-data, nonlinear problems with iterative optimization. Because a network composes many functions, its optimization problem is usually non-convex and the loss surface can contain many local minima. A local minimum may be sufficient, but we still seek the best practical solution.

神经网络面对大数据和非线性问题，因此使用迭代优化。由于网络由许多函数复合而成，优化问题通常是 non-convex（非凸）的，损失曲面可能存在许多局部最小值。局部最小值有时已经足够，但实际仍希望找到尽可能好的解。

## IV.1 Optimization algorithms / 优化算法

### IV.1.a Gradient Descent / 梯度下降

Gradient Descent (GD) computes the gradient for each model variable over the entire training set and updates the variable in the direction of the negative gradient until convergence:

Gradient Descent（GD，梯度下降）在整个训练集上计算每个模型变量的梯度，并沿负梯度方向更新，直到收敛：

$$\theta_{t+1}=\theta_t-\alpha\frac{\partial L}{\partial\theta_t},$$

where $\theta_t$ is the variable at step $t$, $\alpha$ the learning rate, and $\partial L/\partial\theta_t$ the loss gradient.

其中 $\theta_t$ 是第 $t$ 步的变量，$\alpha$ 是 learning rate（学习率），$\partial L/\partial\theta_t$ 是损失梯度。

We move in the negative direction because the gradient points toward steepest ascent, while optimization minimizes the loss.

沿负方向更新，是因为梯度指向最陡上升方向，而优化要最小化损失。

**Notes / 注意事项**

- GD is a first-order method: it uses the first derivative only.
- The optimizer step occurs at the end of the epoch after the entire training set has been processed.
- If data is split into batches, gradients can be accumulated and divided by the number of iterations before the single epoch-end update.
- GD has drawbacks: an epoch-end step can take a long time; its accurate full-dataset gradient lacks the useful noise that helps avoid saddle points, so GD tends to underfit; and full-dataset gradients are expensive for large datasets.

- GD 是一阶方法，只使用一阶导数。
- 优化器在遍历完整训练集后、epoch 结束时更新一次。
- 若数据分成多个 batch，可以累计梯度，在 epoch 末除以迭代次数后更新一次。
- GD 的缺点是：每个更新步骤可能耗时很长；全数据精确梯度缺少有助于避开鞍点的噪声，因此 GD 倾向于欠拟合；对大数据集计算全量梯度也很昂贵。

```python
def GD(model, loss_fn, optimizer, training_dataloader, epochs, lr):
    for epoch in range(epochs):
        loss = 0
        optimizer.zero_grad()
        for iter, batch in enumerate(training_dataloader):
            x, y = batch
            y_pred = model(x)
            loss = loss_fn(y_pred, y) / len(training_dataloader)
            loss.backward()
        optimizer.step()
```

### IV.1.b Stochastic Gradient Descent / 随机梯度下降

Stochastic Gradient Descent (SGD) performs an optimizer step at each iteration using a small batch. The original definition uses batch size 1, but practical SGD uses small batches such as 4, 8, 16, 32, or 64. The update rule is the same:

Stochastic Gradient Descent（SGD，随机梯度下降）使用小批次并在每次迭代更新。原始定义的 batch size 为 1，但实际常用 4、8、16、32 或 64 等小批次。更新规则相同：

$$\theta_{t+1}=\theta_t-\alpha\frac{\partial L}{\partial\theta_t}.$$

SGD is first-order and much faster than GD. Its gradient is noisier because a small batch does not represent the full data distribution; this noise can help avoid saddle points. Larger batches reduce noise. Implementation-wise, its key difference from GD is that `optimizer.step()` is called at each iteration rather than at the epoch end.

SGD 是一阶方法，速度远快于 GD。由于小 batch 不能完整代表数据分布，梯度更有噪声；这些噪声有助于避开鞍点，batch 越大噪声越小。实现上，它与 GD 的关键区别是每次迭代都调用 `optimizer.step()`，而不是在 epoch 末调用。

```python
def SGD(model, loss_fn, optimizer, training_dataloader, epochs, lr):
    for epoch in range(epochs):
        for iter, batch in enumerate(training_dataloader):
            optimizer.zero_grad()
            x, y = batch
            y_pred = model(x)
            loss = loss_fn(y_pred, y)
            loss.backward()
            optimizer.step()
```

### IV.1.c SGD with Momentum / 带动量的 SGD

SGD with momentum adds a momentum term so the optimizer can converge faster:

带动量的 SGD 添加 momentum（动量）项，使优化器更快收敛：

$$m_{t+1}=\beta m_t-\alpha\frac{\partial L}{\partial\theta_t},$$

$$\theta_{t+1}=\theta_t+m_{t+1}.$$

Here $m_t$ is momentum and $\beta$ is usually $0.9$. It is a first-order method; $m_0$ is usually zero. Momentum accumulates information from one iteration to the next, similar to but not exactly an exponential moving average. On a steep slope, velocity increases rapidly and can overshoot saddle points.

其中 $m_t$ 是动量，$\beta$ 通常为 $0.9$。它是一阶方法，$m_0$ 通常为 0。动量把连续迭代的信息累积起来，类似但不完全等同于指数移动平均。在陡峭斜率上，速度会快速增加，从而越过鞍点。

### IV.1.d Nesterov Momentum / Nesterov 动量

Nesterov momentum (NAG) anticipates the update direction by evaluating the gradient at a point slightly ahead:

Nesterov momentum（NAG）通过在当前点稍微前移的位置计算梯度，预先估计更新方向：

$$\tilde{\theta}_{t+1}=\theta_t+\beta m_t,$$

$$m_{t+1}=\beta m_t-\alpha\nabla_{\theta}L(\tilde{\theta}_{t+1}),$$

$$\theta_{t+1}=\theta_t+m_{t+1}.$$

Steps: compute the look-ahead point, compute the adjusted velocity, and perform the update.

步骤：计算 look-ahead（前瞻）点；计算调整后的速度；更新变量。

### IV.1.e RMSprop / RMSprop

RMSprop divides the learning rate by the square root of accumulated squared gradients, reducing oscillations and producing a different step size for each variable:

RMSprop 用累积梯度平方和的平方根缩放学习率，从而减少振荡，并为每个变量产生不同步长：

$$v_{t+1}=\beta v_t+(1-\beta)\left(\nabla_\theta L\odot\nabla_\theta L\right),$$

$$\theta_{t+1}=\theta_t-\alpha\frac{\nabla_\theta L}{\sqrt{v_{t+1}}+\epsilon}.$$

Here $\beta$ is usually $0.99$ and $\epsilon$ avoids numerical instability. The notes call RMSprop a second-order method because it uses the second moment of the gradient. Since squared gradients approximate variance when the mean is assumed zero,

其中 $\beta$ 通常为 $0.99$，$\epsilon$ 用于避免数值不稳定。讲义将 RMSprop 称为二阶优化方法，因为它使用梯度的二阶矩。假设均值为 0，梯度平方可以近似方差：

$$\operatorname{Var}(X)=\mathbb{E}[(X-\mu)^2],$$

$$\operatorname{Var}(\nabla L(\theta_t))\approx\mathbb{E}[\nabla L(\theta_t)^2]\approx \beta v_t+(1-\beta)(\nabla L\odot\nabla L).$$

This forms a running estimate of gradient variance and is why RMSprop has an adaptive learning rate.

这形成梯度方差的 running estimate（运行估计），因此 RMSprop 具有自适应学习率。

### IV.1.f Adam - Adaptive Moment Estimation / Adam - 自适应矩估计

Adam combines RMSprop with SGD with momentum: squared gradients scale the learning rate and momentum helps escape saddle points.

Adam 将 RMSprop 与带动量的 SGD 结合：梯度平方用于缩放学习率，动量帮助避开鞍点。

$$m_{t+1}=\beta_1m_t+(1-\beta_1)\nabla_\theta L,$$

$$v_{t+1}=\beta_2v_t+(1-\beta_2)(\nabla_\theta L\odot\nabla_\theta L),$$

$$\hat{m}_{t+1}=\frac{m_{t+1}}{1-\beta_1^{t+1}},\qquad
\hat{v}_{t+1}=\frac{v_{t+1}}{1-\beta_2^{t+1}},$$

$$\theta_{t+1}=\theta_t-\alpha\frac{\hat{m}_{t+1}}{\sqrt{\hat{v}_{t+1}}+\epsilon}.$$

$m$ is the running mean (first moment) of gradients and $v$ the running variance (second moment) for each gradient entry.

$m$ 是梯度的一阶矩运行均值，$v$ 是每个梯度元素的二阶矩运行方差。

**Bias correction / 偏差修正：** $m$ and $v$ start at zero, so early estimates are biased toward zero. Adam divides by $1-\beta^{t+1}$ to correct this. For the first step, $m_0=0$ gives

**偏差修正：**由于 $m$ 和 $v$ 从 0 开始，早期估计偏向 0。Adam 用 $1-\beta^{t+1}$ 除以它们进行修正。第一步若 $m_0=0$，则

$$\hat{m}_1=\frac{\beta_1m_0+(1-\beta_1)\nabla L}{1-\beta_1}=\nabla L.$$

### IV.1.g Newton's Method and its Variants / Newton 方法及其变体

Newton's method uses second derivatives and can converge in fewer iterations than SGD, but computing the inverse Hessian is expensive. Newton-Raphson root finding is

Newton 方法使用二阶导数，可能比 SGD 用更少迭代次数收敛，但求 Hessian 逆矩阵非常昂贵。Newton-Raphson 求根为

$$x_{t+1}=x_t-\frac{f(x_t)}{f'(x_t)}.$$

For minimization, the single-variable update is

用于最小化时，单变量更新为

$$x_{t+1}=x_t-\frac{f'(x_t)}{f''(x_t)},$$

and for matrix parameters

矩阵参数的更新为

$$\theta_{t+1}=\theta_t-H^{-1}\nabla_\theta L(\theta_t),$$

where $H$ is the Hessian of second derivatives.

其中 $H$ 是由二阶导数组成的 Hessian 矩阵。

Newton is a second-order method but is not faster than SGD in wall-clock time; it converges in fewer iterations while each iteration is expensive. It generally needs the entire training set and is impractical for large deep-learning problems. L-BFGS approximates the Hessian and is more practical, but still requires full-data information and is not ideal for large datasets.

Newton 是二阶方法，但按实际时间不一定比 SGD 快；它用更少迭代收敛，却使每次迭代更昂贵。它通常需要完整训练集，在大型深度学习问题中不实用。L-BFGS 近似 Hessian，较为实用，但仍需要全量数据，不适合大数据集。

### IV.1.h Second-order confusion / 关于二阶方法的澄清

- The notes classify Adam, RMSprop, and SGD as first-order methods in the optimization-order sense:
  - Adam uses first and second moments of the gradient.
  - RMSprop uses the second moment.
  - SGD uses neither moment estimate.
- Gauss-Newton is a second-order method and uses a Hessian-like matrix.

- 按讲义对优化阶数的说明，Adam、RMSprop 和 SGD 都属于一阶方法：Adam 使用梯度一阶矩和二阶矩，RMSprop 使用二阶矩，SGD 不使用矩估计。
- Gauss-Newton 使用 Hessian 类矩阵，属于二阶方法。

## IV.2 Optimization problems and solutions / 优化问题及解决方案

### IV.2.a Overfitting vs. underfitting / 过拟合与欠拟合

Training minimizes training loss, but a model with too much capacity may fit training data too well. Causes of overfitting include:

训练过程最小化训练损失，但容量过大的模型可能把训练数据拟合得过好。过拟合原因包括：

- The model is too complex and memorizes training data instead of learning general patterns.
- There is too little data to learn general patterns.
- Training continues after the model has learned relevant features and starts learning noise.

- 模型过于复杂，记忆训练数据而不学习一般模式。
- 数据太少，只能学习适合小数据集的特定模式。
- 训练没有及时停止，模型在学到有用特征后继续学习数据噪声。

Overfitting can be detected through the validation loss. If the generalization gap, the difference between training and validation loss, becomes large, training loss decreases while validation loss increases or stays constant.

可以通过 validation loss（验证损失）检测过拟合。如果 generalization gap（泛化间隙，即训练损失与验证损失的差异）过大，通常表现为训练损失下降而验证损失上升或保持不变。

**Solutions / 解决方案**

- Collecting more data is not usually a practical solution because dataset creation is difficult and expensive; data augmentation can create more variations from existing data.
- Regularization makes training harder so the network learns general patterns. Examples include weight decay, dropout, and data augmentation.
- Early stopping stops training when the gap grows. It is not a regularization term because it does not make training harder.
- Hyperparameter tuning can reduce model capacity.

- 直接收集更多数据通常不现实，因为数据集创建困难且昂贵；data augmentation 可以从已有数据产生更多变体。
- 正则化增加训练难度，迫使网络学习一般模式，例如 weight decay、dropout 和数据增强。
- Early stopping（早停）在泛化间隙增大时停止训练。它不是正则化项，因为它没有增加训练难度。
- 超参数调节可以降低模型容量。

**Underfitting / 欠拟合：** A model underfits when it cannot reduce training loss enough to solve the training data. Causes include insufficient capacity or a poor architecture, too few epochs, or a basic optimizer stuck at a saddle point.

**欠拟合：**当模型无法把训练损失降到足够低、无法解决训练数据时就是欠拟合。原因包括容量不足或架构不佳、训练轮次不足，或基础优化器卡在鞍点。

It can be detected when training loss is still decreasing at the end of training, or when training accuracy is low and reconstructed outputs are poor. Solutions are increasing model capacity, training longer, using a better optimizer, or reducing a learning rate that is oscillating around the minimum.

如果训练结束时训练损失仍在下降，或训练准确率低、重建结果差，就可能是欠拟合。解决方法包括增大模型容量、训练更多轮次、使用更好的优化器，或降低在最小值附近振荡的学习率。

### IV.2.b Vanishing and exploding gradients / 梯度消失与梯度爆炸

Exploding gradients occur when gradients are too large, making optimizer steps too large and causing divergence. Causes include recurrent cells whose recurrent matrix has an eigenvalue greater than 1, missing normalization, and bad initialization with very large weights.

梯度爆炸发生在梯度过大、优化器步长过大并导致模型发散时。原因包括：RNN 中循环矩阵的特征值大于 1；缺少 normalization；权重初始化过大。

Solutions:

解决方案：

- **Gradient clipping:** clip gradients to a chosen value. This is common in RNNs but does not help vanishing gradients.
- **Normalization:** normalize activations after layers so they do not become too large; examples are batch and layer normalization.
- **Weight initialization:** use Xavier or Kaiming initialization to control activation magnitude.

- **梯度裁剪：**把梯度裁剪到指定值，RNN 中很常见，但不能解决梯度消失。
- **归一化：**在层后归一化激活，避免数值过大，例如 batch normalization 和 layer normalization。
- **权重初始化：**使用 Xavier 或 Kaiming 初始化控制激活幅度。

### IV.2.c Learning rate scheduling / 学习率调度

Learning-rate scheduling decreases the learning rate as training progresses. Smaller later steps help the optimizer converge to a minimum and, when used correctly, can also act as regularization.

Learning-rate scheduling（学习率调度）随着训练推进降低学习率。后期更小的步长有助于收敛到最小值，正确使用时也可作为正则化。

For a strictly convex function, the Robbins-Monro conditions given in the notes are:

对于严格凸函数，讲义给出的 Robbins-Monro 条件为：

- $\alpha$ is the initial learning rate.
- $a_n\ge0$ for all $n\ge0$.
- $\displaystyle\sum_{n=1}^{\infty}a_n=\infty$.
- $\displaystyle\sum_{n=1}^{\infty}a_n^2<\infty$.
- $a_n\propto a$ for $n>0$.

- $\alpha$ 是初始学习率。
- 对所有 $n\ge0$，$a_n\ge0$。
- $\sum_{n=1}^{\infty}a_n=\infty$。
- $\sum_{n=1}^{\infty}a_n^2<\infty$。
- 当 $n>0$ 时，$a_n$ 与 $a$ 成比例。

### IV.2.d Regularization / 正则化

Regularization prevents overfitting by adding constraints or secondary objectives. It generally makes training harder, so the model learns more general patterns. Training loss may be higher while validation loss is lower, reducing the generalization gap.

正则化通过增加约束或次要目标防止过拟合。它通常增加训练难度，迫使模型学习更一般的模式。结果可能是训练损失更高、验证损失更低，从而缩小泛化间隙。

#### L1 and L2 regularization, and weight decay / L1、L2 正则化与权重衰减

The common penalties are

常见惩罚项为

$$L_1=\lambda\sum_{i=1}^{|\Theta|}|\theta_i|,$$

$$L_2=\frac{1}{2}\lambda\sum_{i=1}^{|\Theta|}\theta_i^2.$$

For L2, the regularized loss and gradient are

以 L2 为例，正则化损失和梯度为

$$L_{\mathrm{reg}}=L+\frac{1}{2}\lambda\sum_{i=1}^{|\Theta|}\theta_i^2,$$

$$\frac{\partial L_{\mathrm{reg}}}{\partial\theta_{l,i,j}}=\frac{\partial L}{\partial\theta_{l,i,j}}+\lambda\theta_{l,i,j}.$$

$L_1$ is also called Lasso and tends to create sparse weights. $L_2$ is also called Ridge and tends to make all weights small. L2 is more common because it is easier to compute. If $\lambda$ is too large, the model cannot learn; if too small, it has no meaningful effect.

$L_1$ 也称 Lasso，倾向于产生稀疏权重；$L_2$ 也称 Ridge，倾向于让所有权重变小。L2 更常见，因为计算更容易。$\lambda$ 太大时模型无法学习，太小时则没有明显效果。

Weight decay is added to the optimizer rather than the loss:

Weight decay（权重衰减）加在优化器而不是损失函数中：

$$\theta_{t+1}=\theta_t-\alpha\left(\frac{\partial L}{\partial\theta_t}+\lambda\theta_t\right)=\theta_t-\alpha\frac{\partial L}{\partial\theta_t}-\alpha\lambda\theta_t.$$

For regular SGD, weight decay is equivalent to L2 regularization. For Adam it is not exactly equivalent, because the decay term is outside the adaptive scaling:

对于普通 SGD，weight decay 等价于 L2 正则化。对于 Adam，它不完全等价，因为衰减项位于自适应缩放之外：

$$\theta_{t+1}=\theta_t-\alpha\left(\frac{\hat m_{t+1}}{\sqrt{\hat v_{t+1}}+\epsilon}+\lambda\theta_t\right).$$

#### Dropout / Dropout

Dropout randomly drops neurons during training, preventing the model from relying on any one neuron and reducing co-adaptation. It is a widely used regularization method.

Dropout 在训练期间随机丢弃神经元，使模型不能依赖某个单一神经元，并减少神经元之间的 co-adaptation（协同适应）。它是常用正则化方法。

- Dropout introduces $p$. In the literature $p$ may mean keep probability; in PyTorch it means drop probability.
- A layer with drop probability $p_{\mathrm{drop}}$ drops that fraction of neurons or convolution channels.
- During training neurons are dropped; during inference, standard dropout scales activations by keep probability: $x^\star=x\cdot p_{\mathrm{keep}}$.
- At each iteration a different random subnetwork is trained, which is why dropout can be viewed as an ensemble of models.
- Dropout is usually placed last in a block: Linear $\to$ Normalization $\to$ Activation $\to$ Dropout.
- Dropout drops neurons or channels, not weights. In affine layers individual neurons are dropped; in convolutional layers entire channels are dropped.

- Dropout 引入 $p$。文献中 $p$ 可能表示保留概率，而 PyTorch 中通常表示丢弃概率。
- 丢弃概率为 $p_{\mathrm{drop}}$ 的层会丢弃该比例的神经元或卷积通道。
- 训练时丢弃神经元；推理时标准 dropout 将激活乘以保留概率：$x^\star=x\cdot p_{\mathrm{keep}}$。
- 每次迭代随机选择不同子网络，因此 dropout 可视为多个模型的集成。
- Dropout 通常放在块末尾：Linear $\to$ Normalization $\to$ Activation $\to$ Dropout。
- Dropout 丢弃的是神经元或通道，而不是权重。仿射层随机丢弃单个神经元，卷积层丢弃整个通道。

**Inverse dropout / 逆 dropout：** To avoid inference overhead, scale surviving activations during training by $1/p_{\mathrm{keep}}$, so their expected magnitude remains unchanged at inference.

**逆 dropout：**为避免推理时的额外计算，在训练期间把保留的激活乘以 $1/p_{\mathrm{keep}}$，使推理时的期望幅度保持不变。

#### Data augmentation / 数据增强

Data augmentation virtually increases training-set variety by applying random transformations such as rotation, scaling, translation, flipping, and cropping. The physical dataset size stays the same; each epoch sees different variants with probability $p$.

数据增强通过旋转、缩放、平移、翻转和裁剪等随机变换，虚拟增加训练集多样性。数据集物理大小不变；每个 epoch 以概率 $p$ 看到不同变体。

It is usually applied to image data but can apply to any data. It is performed randomly, only on the training split, usually in the data loader rather than the model. Transformations must fit the task, and in supervised learning labels must be transformed consistently.

它通常用于图像，也可用于其他数据。变换随机执行，只作用于训练集，通常在 data loader 中而不是模型中实现。变换必须符合任务；监督学习中还必须同步变换标签。

### IV.2.e Batch normalization / 批归一化

Batch Normalization (BN) normalizes layer neurons to make optimization easier and convergence faster. For corresponding neurons created by the same weights, compute

Batch Normalization（BN，批归一化）对层中神经元进行归一化，使优化更容易、收敛更快。对于由同一组权重产生的对应神经元，计算

$$\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},$$

then learn scale and shift:

然后学习缩放与平移：

$$y=\gamma\hat{x}+\beta.$$

Here $\mu$ is activation mean, $\sigma^2$ variance, $\epsilon$ a small stability constant, and $\gamma,\beta$ learnable parameters. They need not make the final mean and standard deviation exactly 0 and 1.

其中 $\mu$ 是激活均值，$\sigma^2$ 是方差，$\epsilon$ 是避免数值不稳定的小常数，$\gamma$ 与 $\beta$ 是可学习参数。最终均值和标准差不一定严格为 0 和 1。

For affine layers, normalization is across the batch for each neuron. This is the first layer that breaks the abstraction of batch-instance independence, because each sample's neuron is normalized using corresponding neurons in other samples.

对仿射层，按每个神经元在 batch 维上归一化。这是第一个打破 batch 中样本独立抽象的层，因为一个样本的神经元会使用其他样本对应神经元的信息。

For a convolutional output of shape $(N,H,W,C)$, normalization is across $N,H,W$ independently for each channel $C$; the mean has shape $(1,1,1,C)$.

对于形状为 $(N,H,W,C)$ 的卷积输出，对每个通道 $C$ 在 $N,H,W$ 维上归一化；均值数组形状为 $(1,1,1,C)$。

During training, mean and variance are computed from each batch. During inference, a single instance may be processed, so training maintains running statistics:

训练时从每个 batch 计算均值和方差；推理时可能一次只有一个样本，因此训练期间维护运行统计量：

$$\mu_{\mathrm{running}}=\beta\mu_{\mathrm{running}}+(1-\beta)\mu_{\mathrm{batch}},$$

$$\sigma^2_{\mathrm{running}}=\beta\sigma^2_{\mathrm{running}}+(1-\beta)\sigma^2_{\mathrm{batch}}.$$

The running-average weight $\beta$ is usually $0.9$. During inference, these precomputed statistics normalize activations. The learned $\gamma$ and $\beta$ are used in both training and inference. For 64 affine neurons, the two parameter vectors contain $2\times64=128$ parameters; for 32 convolution channels they contain $2\times32=64$.

运行平均权重 $\beta$ 通常为 $0.9$。推理时使用预计算统计量归一化激活；可学习的 $\gamma$ 和 $\beta$ 在训练和推理中都使用。64 个仿射神经元对应两个向量，共 $2\times64=128$ 个参数；32 个卷积通道对应 $2\times32=64$ 个参数。

**Problems / 问题**

- A small batch can give unrepresentative statistics and too much noise. For batch size below 16, consider other normalization.
- BN is sometimes called a regularizer because batch statistics add noise, but this effect is mild. It is not a primary regularizer like dropout or L1/L2.

**问题：**小 batch 可能导致统计量不代表整个训练集，并引入过多噪声；batch size 小于 16 时应考虑其他归一化方法。BN 有时因批统计量噪声而被称作正则化，但效果较弱，不应替代 dropout 或 L1/L2。

**Other normalization techniques / 其他归一化技术**

- Layer normalization normalizes across all features of each instance and is useful in Transformers; for a convolution it can cover the entire tensor.
- Instance normalization normalizes each channel independently in a convolutional layer.
- Group normalization divides channels into groups and normalizes each group. It often works better than BN for batch sizes below 16. Layer normalization is the special case with one group.

- Layer normalization 在每个样本的全部特征上归一化，对 Transformer 很有用；在卷积中可以覆盖整个张量。
- Instance normalization 在卷积层中对每个通道独立归一化。
- Group normalization 将通道分组、对每组独立归一化；batch size 小于 16 时常优于 BN。只有一个组时可看作 LayerNorm 的特殊情况。

### IV.2.f Hyperparameter tuning / 超参数调节

Hyperparameter tuning seeks values that allow convergence and good generalization. Common hyperparameters are learning rate, batch size, number of epochs, optimizer, hidden-layer size, and activation functions.

超参数调节寻找既能收敛又能在未见数据上泛化的参数。常见超参数包括学习率、batch size、epoch 数、优化器、隐藏层大小和激活函数。

Good starting points from theory:

基于理论的起点：

1. Learning rate: use a scheduler to reduce sensitivity to a poor initial value.
2. Activations: start with ReLU or variants.
3. Optimizer: Adam and variants are good starting points.
4. Hidden-layer size: start small and grow gradually.

1. 学习率：使用 scheduler，降低初始学习率选错的影响。
2. 激活函数：从 ReLU 或其变体开始。
3. 优化器：Adam 及其变体是很好的起点。
4. 隐藏层大小：先从小模型开始，再逐步增大。

Search methods:

搜索方法：

- **Grid search:** train every combination on a predefined grid; simple but very expensive for a large search space.
- **Random search:** sample hyperparameters from distributions; often more efficient because it does not train every combination.
- **Bayesian optimization:** balances exploration of a wide range and exploitation of promising regions; more complex and computationally costly, and may not outperform random search enough to justify the cost.

- **网格搜索：**在预定义网格的每个组合上训练；简单，但搜索空间大时非常昂贵。
- **随机搜索：**从分布中随机采样超参数；通常更高效，因为不需要训练所有组合。
- **贝叶斯优化：**平衡广泛探索与对有前景区域的利用；更复杂且计算成本高，性能优势有时不足以抵消成本。

### IV.2.g Weight initialization / 权重初始化

Weights should be initialized randomly rather than all to zero or one. Equal initialization makes groups of weights receive identical updates, preventing complex patterns. A range that is too large causes exploding gradients; a range that is too small yields tiny gradients and negligible updates.

权重应随机初始化，而不是全部初始化为同一值。相同初始化会使一组权重收到相同更新，无法学习复杂模式。范围过大会导致梯度爆炸；范围过小会产生过小梯度，更新几乎不起作用。

#### Xavier initialization / Xavier 初始化

Xavier, or Glorot, initialization keeps gradient and activation scales roughly consistent across layers and is suitable for sigmoid and Tanh. If $s=\sum_i x_iw_i$ and $x,w$ are independent with zero mean,

Xavier（又称 Glorot）初始化使各层梯度和激活尺度大致一致，适合 sigmoid 和 Tanh。若 $s=\sum_i x_iw_i$，且 $x,w$ 独立、均值为 0，则

$$\operatorname{Var}(s)=n\operatorname{Var}(x)\operatorname{Var}(w).$$

Keeping output variance equal to input variance gives $\operatorname{Var}(w)=1/n$, where $n$ is the number of input units, not the batch size.

要让输出方差与输入方差相同，应取 $\operatorname{Var}(w)=1/n$，其中 $n$ 是输入单元数量，而不是 batch size。

For $n_{\mathrm{in}}$ input units and $n_{\mathrm{out}}$ output units, the common forms are

对于 $n_{\mathrm{in}}$ 个输入单元和 $n_{\mathrm{out}}$ 个输出单元，常见形式为

$$W\sim\mathcal{N}\left(0,\frac{2}{n_{\mathrm{in}}+n_{\mathrm{out}}}\right),$$

or the course form

课程中要求掌握的形式为

$$W\sim\mathcal{N}\left(0,\frac{1}{n_{\mathrm{in}}}\right),$$

and the uniform form

均匀分布形式为

$$W\sim\operatorname{Uniform}\left(-\sqrt{\frac{6}{n_{\mathrm{in}}+n_{\mathrm{out}}}},\sqrt{\frac{6}{n_{\mathrm{in}}+n_{\mathrm{out}}}}\right).$$

#### Kaiming initialization / Kaiming 初始化

Kaiming, or He, initialization is designed for ReLU-family activations. Because ReLU outputs zero for negative input, it changes the variance. He initialization uses

Kaiming（又称 He）初始化为 ReLU 系列激活设计。由于 ReLU 对负输入输出 0，它会改变方差，因此 He 初始化使用

$$W\sim\mathcal{N}\left(0,\frac{2}{n_{\mathrm{in}}}\right),$$

or

或者

$$W\sim\operatorname{Uniform}\left(-\sqrt{\frac{6}{n_{\mathrm{in}}}},\sqrt{\frac{6}{n_{\mathrm{in}}}}\right).$$

**Summary / 总结：** Xavier suits sigmoid and Tanh and considers input/output sizes; Kaiming is tailored to ReLU and focuses on input size.

**总结：**Xavier 适用于 sigmoid 和 Tanh，并考虑输入和输出层大小；Kaiming 针对 ReLU，主要考虑输入层大小。

### IV.2.h Optimization problems / 优化问题

- **Mismatch of distribution:** Training and validation sets come from different distributions. The model learns training data but fails to generalize.
- **Validation too easy or data leakage:** The validation set is too small/easy, or data from it accidentally enters training. The validation loss becomes unrealistically low.
- **Underfitting:** The model cannot solve the training set, so it also fails on validation. The architecture or optimization may be inadequate.

- **分布不匹配：**训练集与验证集来自不同分布，模型学好训练集却无法泛化。
- **验证集过容易或数据泄漏：**验证集太小、太简单，或验证数据意外进入训练，使验证损失异常低。
- **欠拟合：**模型无法解决训练集，因此验证集也表现差；架构或优化过程可能不足。

## IV.3 Transfer Learning / 迁移学习

Transfer learning addresses limited data and expensive training by adapting a pretrained model rather than training from scratch.

Transfer learning（迁移学习）通过调整预训练模型而不是从零训练，解决数据有限和训练成本高的问题。

- **Pretrained model:** trained on a large source distribution $P_1$ and has learned transferable features.
- **Adaptation:** for a smaller target distribution $P_2$, replace and train the final classifier; optionally fine-tune more layers with a lower learning rate when target data is sufficiently large.
- **Benefits:** less labeled data and computation, with better accuracy from previously learned features.

- **预训练模型：**在大型源分布 $P_1$ 上训练，学习可迁移特征。
- **适配：**面对较小目标分布 $P_2$，替换并训练最后的分类器；若目标数据足够多，可用较低学习率微调更多层。
- **优点：**减少标注数据和计算资源需求，并利用已有特征提升准确率。

Transfer learning works best when the tasks share input type, the source task has much more data, and low-level source features are relevant to the target.

当任务输入类型相同、源任务数据远多于目标任务，且源任务的低级特征对目标任务有用时，迁移学习最有效。

## IV.4 Questions / 题目

1. **Optimizers:**
   - What is the main difference between GD and SGD?
   - Name two advantages of SGD.
   - Why is RMSprop adaptive?
   - What is Adam bias correction, and why is it absent from RMSprop?
   - True or false: Adam with and without bias correction have different global minima.
   - Which two optimizers does Adam combine?
   - Why is SGD with momentum better than SGD?
   - Why do we step in the negative gradient direction?
   - Write the SGD step for maximizing rather than minimizing the loss.
2. **Overfitting and underfitting:**
   - Define overfitting in one short sentence.
   - Define underfitting in one short sentence.
   - State two behaviors indicating underfitting.
   - Give a possible reason for validation loss being lower than training loss.
   - In one word, what is the go-to solution to overfitting?
3. **Regularization:**
   - The term “regularization term” is ambiguous. What are its two usages?
   - What is the effect of L1 and L2 regularization on weights?
   - Give two differences between L1/L2 regularization and weight decay.
   - How can inference overhead from dropout be avoided?
   - Explain regular dropout during training and inference, distinguishing $p_{\mathrm{drop}}$ and $p_{\mathrm{keep}}$.
   - Why is data augmentation regularization?
   - Why is early stopping not regularization?
4. **Batch normalization:** for output shape $8\times16$ and $y=\operatorname{BN}(x)=\gamma\odot x_{\mathrm{norm}}+\beta$:
   - What are the dimensions of $\gamma$ and $\beta$?
   - Derive $\partial L/\partial\gamma$ and $\partial L/\partial\beta$, and show NumPy code.
   - Why is batch normalization sometimes called regularization?
   - Why save running mean and variance during training?
   - Which optimization problems can BN help solve?
5. **Hyperparameter tuning:** what is the main bottleneck of grid search?
6. **Weight initialization:** which scheme fits ReLU and how does it affect activation output? What happens if all weights start equal?
7. **Transfer learning:** explain one course scenario and how transfer learning was used.

**中文：**题目要求逐项比较 GD/SGD、解释过拟合与欠拟合、区分正则化和权重衰减、推导 BN 参数梯度，并说明超参数搜索、权重初始化和迁移学习的课程应用。

## IV.5 Answers / 参考答案

1. **Optimizers:**
   - GD updates at epoch end; SGD updates every iteration.
   - SGD takes more steps per unit time and converges faster; its noise can help escape saddle points.
   - RMSprop adapts each parameter's learning rate according to gradient magnitude.
   - Adam bias correction removes the initialization bias of $m$ and $v$ toward zero. RMSprop historically did not include it.
   - False: the objective and global minimum are unchanged, although the optimizers can reach different local minima and Adam with correction may converge faster.
   - Adam combines RMSprop and momentum.
   - Momentum helps escape saddle points and accelerates movement in useful directions.
   - Gradients point toward steepest ascent, so minimization uses the negative direction. For maximization:
     $$\theta_{t+1}=\theta_t+\alpha\frac{\partial L}{\partial\theta_t}.$$

   **优化器：**GD 在 epoch 末更新，SGD 每次迭代更新。SGD 每单位时间更新次数更多且收敛快；噪声可帮助逃离鞍点。RMSprop 根据梯度幅度为各参数自适应调节学习率。Adam 的偏差修正消除 $m,v$ 初始为 0 造成的偏置；全局最小值不变，但可能到达不同局部最小值。Adam 结合 RMSprop 与动量。梯度指向最陡上升方向，因此最小化时使用负梯度；最大化时使用上式正号更新。

2. **Overfitting and underfitting:**
   - Overfitting: the model performs very well on training data but fails to generalize.
   - Underfitting: the model fails to perform well even on training data.
   - Underfitting indicators: training loss is still decreasing when training stops; training accuracy is low.
   - Validation loss can be lower because the validation set is easier, training is in an early underfitting phase, or there is an implementation bug.
   - The one-word solution to overfitting is **regularization**.

   **过拟合与欠拟合：**过拟合是训练集表现很好但泛化失败；欠拟合是训练集上也表现不好。欠拟合表现为训练结束时训练损失还在下降或训练准确率很低。验证损失较低可能因为验证集更容易、训练初期仍欠拟合，或实现有 bug。过拟合的关键词解决方案是 **regularization（正则化）**。

3. **Regularization:**
   - It can mean a method that makes training harder and forces generalization, or an additional objective added to training.
   - L1 pushes some weights to zero and creates sparsity; L2 distributes penalty across weights and makes them smaller but not necessarily zero.
   - L1/L2 are added to the loss; weight decay is added to the optimizer. Weight decay is also scaled by the learning rate.
   - Inverse dropout scales surviving neurons during training by $1/p_{\mathrm{keep}}$.
   - Standard dropout drops neurons/channels with probability $p_{\mathrm{drop}}$ during training and scales by $p_{\mathrm{keep}}$ during inference.
   - Data augmentation virtually increases training variety, making training harder and encouraging general features.
   - Early stopping terminates training when the gap grows; it does not make training harder and therefore is not a regularization term.

   **正则化：**“正则化项”既可指增加训练难度、迫使模型泛化的方法，也可指加入训练目标的附加目标。L1 使部分权重为 0，产生稀疏性；L2 在所有权重上分摊惩罚，使权重变小但不一定为 0。L1/L2 加入损失，weight decay 加入优化器并受学习率缩放。逆 dropout 在训练时乘 $1/p_{\mathrm{keep}}$；普通 dropout 训练时按 $p_{\mathrm{drop}}$ 丢弃，推理时乘 $p_{\mathrm{keep}}$。数据增强增加训练多样性和难度；早停只是停止训练，不是正则化项。

4. **Batch normalization:**
   - For output $8\times16$, $\gamma$ and $\beta$ each have shape $(16,)$, so there are 32 learnable scale/shift parameters.
   - With $y=\gamma\odot x_{\mathrm{norm}}+\beta$ and upstream gradient `dout`:
     $$\frac{\partial L}{\partial\gamma}=\sum_{n=1}^{N}\frac{\partial L}{\partial y_n}\odot x_{\mathrm{norm},n},\qquad
     \frac{\partial L}{\partial\beta}=\sum_{n=1}^{N}\frac{\partial L}{\partial y_n}.$$
   - NumPy implementation:

```python
d_gamma = np.sum(dout * x_norm, axis=0)
d_beta = np.sum(dout, axis=0)
```

   - BN adds mild minibatch noise and reduces co-adaptation, so it is sometimes called regularization, but it is not a primary method like dropout or weight decay.
   - Running statistics are stored because inference may process a single instance and cannot compute reliable batch statistics.
   - BN controls activation magnitude and can mitigate vanishing and exploding gradients.

   **批归一化：**输出为 $8\times16$ 时，$\gamma$、$\beta$ 形状均为 $(16,)$，共 32 个缩放/平移参数。梯度和 NumPy 实现如上。BN 通过 batch 噪声和减少协同适应产生轻微正则化效果，但不是 dropout 或 weight decay 的替代。推理时可能只有单样本，必须保存训练期间的运行统计量。BN 控制激活幅度，可缓解梯度消失和爆炸。

5. Grid search becomes impractical because the hyperparameter space is large and each combination requires time-consuming training.

   网格搜索的瓶颈是搜索空间通常很大，而每个组合都需要耗时训练。

6. Kaiming/He initialization fits ReLU:

   Kaiming/He 初始化适合 ReLU：

   $$W\sim\mathcal{N}\left(0,\frac{2}{n_{\mathrm{in}}}\right).$$

   It preserves activation variance across layers and helps prevent dying ReLU. Equal initial weights produce identical updates for many groups of weights, preventing complex learning; weights should be sampled randomly.

   它保持各层激活方差并帮助避免 dying ReLU。若权重初始化相同，许多权重组会收到相同更新，无法学习复杂模式，因此应随机采样。

7. An example is unsupervised pretraining with an Autoencoder: train an Autoencoder to reconstruct a large unlabeled dataset, keep the encoder as a feature extractor, remove the decoder, and attach a classifier trained on a smaller labeled set. Another example is using a pretrained encoder/backbone for segmentation and fine-tuning it on a new dataset.

   一个例子是用 Autoencoder 进行无监督预训练：在大型无标签数据集上训练重建任务，保留 encoder 作为特征提取器，移除 decoder，再接入分类器并在较小有标签数据集上训练。另一个例子是使用预训练 encoder/backbone 做分割，再在新数据集上微调。

---

# V Popular Architectures / 常见架构

## ImageNet performance metrics / ImageNet 性能指标

- **Top-1 score:** whether the sample's top prediction equals the target label.
- **Top-5 score:** whether the target label is among the first five predictions.
- **Top-5 error:** percentage of test samples for which the correct class is not among the top five predictions.

- **Top-1 score：**样本最高概率预测是否等于目标标签。
- **Top-5 score：**目标标签是否出现在前五个预测中。
- **Top-5 error：**正确类别不在前五个预测中的测试样本比例。

## V.1 LeNet / LeNet

LeNet was first used for handwritten digits. Its schematic is Conv $\to$ Pool $\to$ Conv $\to$ Pool $\to$ Conv $\to$ FC.

LeNet 最早用于手写数字识别，结构为 Conv $\to$ Pool $\to$ Conv $\to$ Pool $\to$ Conv $\to$ FC。

- It uses valid convolution, so spatial size shrinks by two pixels on each side.
- The first layer uses six filters of shape $1\times5\times5$, producing six output channels.
- Average pooling is used; max-pooling is more common today.
- The representation is reduced first to 120 and then to 84 units.
- Tanh or sigmoid is used, which is uncommon in modern networks.
- It has about 60k parameters.
- Going deeper reduces width and height while increasing the number of filters.

- 使用 valid convolution，空间尺寸每侧减少两个像素。
- 第一层使用 6 个形状为 $1\times5\times5$ 的卷积核，输出 6 个通道。
- 使用平均池化；如今最大池化更常见。
- 表示先缩减到 120，再缩减到 84 个单元。
- 使用 Tanh 或 sigmoid，这在现代网络中已不常见。
- 约有 60k 个参数。
- 随着深度增加，宽高减小，滤波器数量增加。

## V.2 AlexNet / AlexNet

AlexNet is similar to LeNet but approximately 1000 times larger. It uses max-pooling instead of average pooling, ReLU instead of Tanh/sigmoid, about 60 million parameters, and 8 layers. The first FC input dimension 9216 is the result of flattening, not itself an FC layer; the first FC layer maps $9216\to4096$.

AlexNet 类似 LeNet，但规模约大 1000 倍。它使用最大池化而不是平均池化，使用 ReLU 而不是 Tanh/sigmoid，约有 6000 万个参数，共 8 层。第一个 FC 层的输入维度 9216 来自 flattening（展平）结果，并不是一个独立 FC 层；真正的第一层 FC 是 $9216\to4096$。

## V.3 VGGNet / VGGNet

VGGNet follows Conv $\to$ Pool $\to$ Conv $\to$ Pool $\to$ Conv $\to$ FC:

VGGNet 的结构为 Conv $\to$ Pool $\to$ Conv $\to$ Pool $\to$ Conv $\to$ FC：

- Convolution: $k=3,s=1,p=1$.
- Max-pooling: $2\times2$ filters with stride 2.
- About 138 million parameters and 19 layers.
- It is large, but its simplicity makes it appealing.
- Deeper layers have smaller width and height and more filters.

- 卷积：$k=3,s=1,p=1$。
- 最大池化：$2\times2$ 核、步幅 2。
- 约有 1.38 亿个参数，共 19 层。
- 虽然很大，但结构简单，因此有吸引力。
- 越深空间宽高越小，滤波器数量越多。

## V.4 Skip Connections: Residual Block / 跳跃连接：残差块

As networks became deeper, vanishing gradients became a major optimization bottleneck. Skip, or residual, connections provide an alternate gradient path - a “highway for gradients” - during backpropagation. They allow full-magnitude gradients to pass, make identity mappings easy to learn, and enable deeper networks without degradation.

随着网络变深，梯度消失成为主要优化瓶颈。Skip connection（跳跃连接），也称 residual connection（残差连接），在反向传播中提供额外梯度路径，即“梯度高速通道”。它让满幅度梯度可以通过，使 identity mapping（恒等映射）更容易学习，从而支持更深网络且不明显退化。

The plain scheme is $x^{L-1}\to x^L\to x^{L+1}$. The main path is

普通结构为 $x^{L-1}\to x^L\to x^{L+1}$。主路径为

$$x^{L+1}=F(W^{L+1}x^L+b^{L+1}).$$

With a skip connection,

加入跳跃连接后

$$x^{L+1}=f\left(F(W^{L+1}x^L+b^{L+1})+x^{L-1}\right).$$

For loss $L$ and input $x^{L-1}$,

对于损失 $L$ 和输入 $x^{L-1}$，

$$\frac{\partial L}{\partial x^{L-1}}=
\frac{\partial L}{\partial x^{L+1}}
\frac{\partial x^{L+1}}{\partial x^{L-1}},$$

$$\frac{\partial x^{L+1}}{\partial x^{L-1}}=
1+\frac{\partial F(x^{L-1})}{\partial x^{L-1}},$$

so

因此

$$\frac{\partial L}{\partial x^{L-1}}=
\frac{\partial L}{\partial x^{L+1}}
\left(1+\frac{\partial F(x^{L-1})}{\partial x^{L-1}}\right).$$

The identity term lets a full gradient pass directly. $x^{L-1}$ and $x^{L+1}$ must have the same shape for addition; if concatenating along channels, batch and spatial dimensions must match. When addition is used, the activation is usually applied after the addition, and the extra computation is negligible. The identity is easy to learn, so residual performance should not degrade relative to a plain block.

恒等项让完整梯度可以直接通过。进行加法时，$x^{L-1}$ 和 $x^{L+1}$ 形状必须完全相同；沿通道拼接时，batch 和空间尺寸必须相同。使用加法时，通常在相加后再应用激活函数；额外计算量几乎可以忽略。恒等映射很容易学习，因此残差块的性能不应比普通块更差。

## V.5 ResNet (Residual Networks) / ResNet（残差网络）

ResNet is a deep network built around skip connections and has become a standard design idea in modern deep learning. The lecture example has about 60 million parameters and 152 layers. If dimensionality reduction occurs, gradients cannot flow completely uninterrupted to the first layers; the direct path applies only where tensor dimensions match and addition is possible.

ResNet 是以跳跃连接为核心的深层网络，已成为现代深度学习的标准设计思想。讲义示例约有 6000 万参数、152 层。如果发生降维，梯度不能一路完全不受阻地传到最前层；只有张量维度相同、可以相加的块之间存在直接路径。

## V.6 GoogleNet: Inception Layer / GoogleNet：Inception 层

The Inception idea is to use multiple kernel sizes rather than restrict a model to one. Each block contains four convolution or pooling branches whose outputs are concatenated. Since processing all branches is expensive, $1\times1$ convolutions reduce channel counts before costly operations.

Inception 的思想是同时使用多个卷积核大小，而不是把模型限制为一种核。每个块包含四个卷积或池化分支，最后拼接输出。由于所有分支都计算很昂贵，先用 $1\times1$ 卷积减少通道，再进行昂贵操作。

To keep spatial sizes equal for concatenation, the max-pooling branch uses the “magic triple” $k=3,s=1,p=1$. The architecture processes visual information at multiple scales and aggregates it; $1\times1$ reductions keep computation manageable.

为了让各分支空间尺寸相同、可以拼接，最大池化分支使用“magic triple（魔法三元组）” $k=3,s=1,p=1$。架构在多个尺度处理并聚合视觉信息；$1\times1$ 降维使计算量可控。

## V.7 Autoencoder / 自编码器

An Autoencoder consists of an encoder, a latent space, and a decoder. The encoder extracts meaningful features and compresses the input into a latent representation; the decoder reconstructs the original input. The reconstruction loss compares input and reconstruction, commonly using MSE or MAE. This is unsupervised learning because the input itself supplies the target.

Autoencoder（自编码器）由 encoder、latent space（潜在空间）和 decoder 组成。Encoder 提取有意义特征，将输入压缩为潜在表示；decoder 重建原始输入。重建损失通常使用 MSE 或 MAE，比较输入和重建结果。它属于无监督学习，因为输入本身就是目标。

The latent representation can be multidimensional and can contain high-level features. If it is too small, information cannot pass through and reconstruction becomes difficult and blurry (underfitting). If it is too large, the network may simply copy the input without learning meaningful features (overfitting). Without nonlinearities, an Autoencoder resembles PCA; its advantage is nonlinear dimensionality reduction.

潜在表示可以是多维的，并包含 high-level features（高级特征）。潜在空间太小，信息无法通过，重建困难且模糊（欠拟合）；太大时，网络可能直接复制输入而不学习有意义特征（过拟合）。没有非线性时，Autoencoder 类似 PCA；它的优势是能够进行非线性降维。

A useful scenario is a large dataset with only a small labeled subset, such as medical CT data:

典型应用场景是数据集很大但只有少量有标签数据，例如医学 CT 数据：

1. Train an Autoencoder to reconstruct unlabeled data. The encoder learns relevant features; this is unsupervised learning.
2. After convergence, discard the decoder, attach a small FC classifier after the latent space, and train it on labeled data. The pretrained encoder acts as a feature extractor; this second stage is supervised learning.

1. 训练 Autoencoder 重建无标签数据，让 encoder 学习相关特征；这是无监督学习。
2. 收敛后丢弃 decoder，在潜在空间后接一个小型 FC 分类器，并在有标签数据上训练。此时预训练 encoder 作为特征提取器；第二阶段是监督学习。

## V.8 Fully Convolutional Networks / 全卷积网络

A Fully Convolutional Network (FCN) contains only convolutional layers. With restrictions, it can accept different spatial input sizes without architectural changes. For example, a backbone originally trained on $224\times224$ can receive $240\times240$ images. FC layers require fixed input size because they process the entire input at once.

Fully Convolutional Network（FCN，全卷积网络）只包含卷积层。在一定限制下，它无需改变架构即可接收不同空间尺寸；例如原本接收 $224\times224$ 的 backbone 可以接收 $240\times240$ 图像。FC 层一次处理整个输入，因此要求固定输入尺寸。

However, convolutions are not scale invariant, so changing resolution without further training may reduce performance. In computer vision, FCNs usually use fewer parameters and calculations and extract local features more effectively than fully connected networks.

但卷积不具备尺度不变性，不经额外适配训练而改变分辨率可能导致性能下降。在计算机视觉中，FCN 通常比全连接网络参数更少、计算更少，也更能提取有意义的局部特征。

## V.9 U-Net / U-Net

U-Net is a fully convolutional Autoencoder with skip connections between corresponding encoder and decoder layers.

U-Net 是一种在 encoder 与 decoder 对应层之间加入 skip connections 的全卷积 Autoencoder。

- Skip connections provide a gradient highway and reuse fine-grained encoder features. Compared with a plain ResNet, gradients can reach shallow layers through fewer steps.
- Spatial downsampling loses critical information. As spatial size decreases, channel count is increased to provide more capacity for features. During decoding, spatial size increases and channels are reduced to control computation.
- The latent space is a tensor of shape $B\times C\times H\times W$, not a single vector as in an FC Autoencoder.
- U-Net is widely used for semantic segmentation, depth prediction, image reconstruction, and GAN-related tasks.

- Skip connection 提供梯度高速通道，并复用 encoder 的细粒度特征。与普通 ResNet 相比，梯度通过更少步骤到达浅层。
- 空间下采样会丢失关键信息；空间尺寸减小时增加通道，为特征提供更多容量。解码时空间尺寸增加，再减少通道以控制计算量。
- 潜在空间形状为 $B\times C\times H\times W$ 的张量，而不是 FC Autoencoder 中的单一向量。
- U-Net 广泛用于语义分割、深度预测、图像重建和 GAN 相关任务。

## V.10 Generative Networks / 生成网络

The course introduces two early generative architectures: Variational Autoencoders (VAEs) and Generative Adversarial Networks (GANs).

课程介绍两种早期生成架构：Variational Autoencoders（VAE，变分自编码器）和 Generative Adversarial Networks（GAN，生成对抗网络）。

### V.10.a Variational Autoencoders (VAEs) / 变分自编码器

Instead of encoding one latent vector for reconstruction, a VAE encodes the training-set distribution. Its latent space represents a mean vector and variance vector. During training, the encoder and decoder reconstruct the input, but the decoder receives a sample from the encoded distribution using the reparameterization trick:

VAE 不只是为重建编码一个潜在向量，而是编码整个训练集分布。潜在空间表示均值向量和方差向量。训练时 encoder 与 decoder 重建输入，但 decoder 接收的是从编码分布中采样的值，使用 reparameterization trick（重参数化技巧）：

$$z=\mu+\sigma\epsilon,\qquad \epsilon\sim\mathcal{N}(0,1).$$

Here $\epsilon$ is standard-normal noise, scaled and shifted by the encoded mean and standard deviation.

其中 $\epsilon$ 是标准正态噪声，再由编码分布的均值和标准差缩放、平移。

The loss has two parts:

损失由两部分组成：

1. **Reconstruction loss:** reconstruct the input accurately so the encoder learns meaningful features.
2. **KL-divergence loss:** measure the difference between learned and target distributions. With target mean $\mu_{\mathrm{target}}$ and variance $\sigma^2_{\mathrm{target}}$,

   $$L_{\mathrm{KL}}=\frac{1}{2}\left((\mu-\mu_{\mathrm{target}})^2+\log(\sigma^2)-\log(\sigma^2_{\mathrm{target}})-1\right).$$

1. **重建损失：**尽可能准确重建输入，引导 encoder 学习有意义特征。
2. **KL 散度损失：**衡量学习分布与目标分布的差异。目标均值为 $\mu_{\mathrm{target}}$、方差为 $\sigma^2_{\mathrm{target}}$ 时，公式如上。

At inference: sample Gaussian noise, apply the reparameterization trick, and decode it to generate a new sample. Compared with a regular Autoencoder, a VAE has a distributional latent space, a two-part loss, and samples from the encoded distribution during testing.

推理时：从标准正态分布采样噪声，应用重参数化技巧，再解码生成新样本。与普通 Autoencoder 相比，VAE 的潜在空间表示分布，损失包含两部分，测试时从编码分布采样。

### V.10.b Generative Adversarial Networks (GANs) / 生成对抗网络

A GAN has a generator and a discriminator. The generator creates fake images from Gaussian noise; the discriminator distinguishes real from fake. They are trained simultaneously in competition.

GAN 由 generator（生成器）和 discriminator（判别器）组成。生成器从高斯噪声生成假图像，判别器区分真假；两者同时训练并相互竞争。

Training steps:

训练步骤：

1. Sample Gaussian noise.
2. Generate a fake image and sample a real image.
3. Feed both through the discriminator, labeling fake as 0 and real as 1.
4. Update the discriminator.
5. Feed the fake image through the discriminator again, but label it as 1 to fool the discriminator.
6. Update the generator.

1. 采样高斯噪声。
2. 生成假图像并从训练集采样真图像。
3. 将两者输入判别器，假图像标签为 0，真图像标签为 1。
4. 更新判别器。
5. 再次将假图像输入判别器，但把标签设为 1，试图欺骗判别器。
6. 更新生成器。

The discriminator BCE loss is

判别器 BCE 损失为

$$L_D=-\frac{1}{2N}\sum_{i=1}^{N}\left[y_i\log D(x_i)+(1-y_i)\log(1-D(G(z_i)))\right].$$

The generator loss is

生成器损失为

$$L_G=-\frac{1}{N}\sum_{i=1}^{N}\log D(G(z_i)).$$

GANs learn the training distribution implicitly, unlike VAEs which model it explicitly. The competing objectives can cause underfitting or mode collapse, where the generator produces one likely image repeatedly. GANs can produce more realistic images than VAEs but have unstable, complex training. Variants include Wasserstein GAN, Least Squares GAN, and Conditional GAN.

GAN 隐式学习训练集分布，而 VAE 显式建模分布。两个目标相互竞争，可能导致欠拟合或 mode collapse（模式崩溃），即生成器反复生成同一张最容易欺骗判别器的图像。GAN 可能比 VAE 生成更真实图像，但训练不稳定且复杂。变体包括 Wasserstein GAN、Least Squares GAN 和 Conditional GAN。

---

## V.11 Questions / 题目

1. **Architectures:**
   - LeNet uses average pooling to reduce spatial size. Give one advantage and one disadvantage over max-pooling.
   - What is the receptive field of a neuron in LeNet's first FC layer?
   - AlexNet uses an $11\times11$ convolutional filter in the first layer. Give two disadvantages.
   - AlexNet uses ReLU instead of sigmoid or Tanh. Explain why, coupled with Kaiming initialization, this allows AlexNet to be deeper than LeNet.
   - In VGGNet, what is the purpose of the convolutional part? Why are FC layers needed at the end?
   - InceptionNet: what was wrong with the first version and how was it solved?
   - Max-pooling usually reduces spatial dimensions. How could it be used inside an Inception block and concatenated with other outputs?
2. **Skip connections:**
   - Why are skip connections a “highway of gradients”?
   - Given $X_{l+1}=X_l+F(X_l)$, with $X_l,X_{l+1}\in\mathbb{R}$ and scalar loss $L$, show the chain-rule formula for $\partial L/\partial X_l$.
   - Give a Python-like implementation of the residual block.
3. **Autoencoders:**
   - For image reconstruction, what loss can be used, what is compared, and is the learning supervised or unsupervised?
   - What happens when the latent space is too small or too large?
   - What linear approach does this Autoencoder resemble, and what is the Autoencoder's advantage?
   - Give a scenario in which an Autoencoder is useful for feature extraction.
4. **U-Net:**
   - Give three advantages of U-Net over a vanilla Autoencoder.
   - How can the loss of spatial information be mitigated?
   - For image reconstruction, do encoder-decoder skip connections make sense? Explain.
5. **Generative networks:**
   - How do GANs and VAEs differ in how they learn the training distribution?
   - Why is vanilla GAN prone to underfitting and mode collapse?
   - How is the generator trained to fool the discriminator?
   - What two loss functions are used in a VAE, and what is their purpose?
   - What do we assume about the training-set distribution in VAEs and GANs?
   - Sampling from an arbitrary distribution is hard. How does a VAE solve this?

## V.12 Answers / 参考答案

1. Average pooling gives every window entry a gradient but is linear; max-pooling is nonlinear. The first FC layer of LeNet sees the full $32\times32$ image. An $11\times11$ kernel is expensive and favors broad over local features. ReLU avoids saturation-driven vanishing gradients, while Kaiming preserves activation variance. VGG convolutions extract features and FC layers provide global receptive fields for classification. Inception reduced the cost of large kernels with $1\times1$ channel-reduction convolutions; max-pooling uses $k=3,s=1,p=1$ to preserve spatial size.

   平均池化让窗口所有元素获得梯度，但它是线性的；最大池化是非线性的。LeNet 第一个 FC 层的感受野是整幅 $32\times32$ 图像。$11\times11$ 卷积核参数和计算昂贵，偏向全局而非局部特征。ReLU 避免饱和导致的梯度消失，Kaiming 保持激活方差。VGG 卷积部分提取特征，FC 层提供分类所需的全局感受野。Inception 通过 $1\times1$ 卷积降通道以降低大核成本；最大池化用 $k=3,s=1,p=1$ 保持空间尺寸。

2. Skip connections add input to output, allowing gradients to bypass a block:

   $$\frac{\partial L}{\partial X_l}=\frac{\partial L}{\partial X_{l+1}}\left(1+\frac{\partial F(X_l)}{\partial X_l}\right).$$

```python
z = conv1(x)
z = relu(z)
z = conv2(z)
x = relu(x + z)
```

   跳跃连接将输入加到输出，使梯度绕过整个块；残差链式法则如上式。

3. MSE or MAE compares input and reconstruction and is unsupervised. A latent space that is too small gives blurry reconstruction; one that is too large permits copying. A nonlinear Autoencoder resembles PCA but learns nonlinear features. With much unlabeled and little labeled data, pretrain the encoder as a feature extractor and attach a classifier.

   MSE 或 MAE 比较输入与重建结果，属于无监督学习。潜在空间过小会重建模糊；过大则可能直接复制输入。非线性 Autoencoder 类似 PCA，但能学习非线性特征。无标签数据多、有标签数据少时，可预训练 encoder 作为特征提取器，再接分类器。

4. U-Net advantages include skip connections, most computation at low dimensions, flexible spatial input sizes, and preservation of local fine-grained features. Increase channels while downsampling. For pure reconstruction, skip connections may let the network memorize and copy the input, weakening the bottleneck.

   U-Net 的优点包括 skip connection、在低维完成大部分计算、支持不同空间尺寸、保留细粒度局部特征。下采样时增加通道。纯重建任务中，skip connection 可能让网络记忆并复制输入，削弱瓶颈作用。

5. VAEs learn the distribution explicitly; GANs learn it implicitly. Competing objectives can cause underfitting or mode collapse. Train the generator by sending fake images through the discriminator with target label 1. VAE combines reconstruction and KL-divergence losses and uses $z=\mu+\sigma\epsilon$, $\epsilon\sim\mathcal{N}(0,1)$, to transform standard-normal noise into the learned distribution.

   VAE 显式学习分布，GAN 隐式学习分布。竞争目标可能导致欠拟合或模式崩溃。训练生成器时，将假图像输入判别器并把目标标签设为 1。VAE 使用重建损失和 KL 散度损失，通过 $z=\mu+\sigma\epsilon$、$\epsilon\sim\mathcal{N}(0,1)$ 将标准正态噪声变为学习到的分布。

---

# VI Recurrent Neural Networks and Transformers / 循环神经网络与 Transformer

So far, the networks have processed independent instances such as individual RGB images. This chapter considers dependent instances with context, such as words in a sentence, consecutive video frames, or related parts of an image.

前面的网络处理相互独立的实例，例如单张 RGB 图像。本章处理带有上下文依赖的实例，例如句子中的词、视频中的连续帧，或同一图像的相关区域。

## VI.1 Recurrent Neural Networks (RNNs) / 循环神经网络

RNNs were designed for sequential data. They maintain memory by feeding the previous time step's output into the current time step. The same weights are reused at every time step, but vanilla RNNs retain only limited history, called short-term memory.

RNN 最初用于序列数据。它把上一个时间步的输出作为当前时间步输入，从而保留记忆。每个时间步使用同一组权重，但 vanilla RNN 只能保留有限历史，即 short-term memory（短期记忆）。

**Components / 组成部分**

- $x_t$: input at time $t$, such as a word or video frame. It is usually a fixed-size vector of dimension $D$ called a token.
- $h_t$: hidden state at time $t$, a memory vector of size $M$ that summarizes previous time steps.
- $o_t$: output at time $t$, the prediction vector, usually of dimension $O$.

- $x_t$：时间 $t$ 的输入，例如一个词或一帧视频，通常是维度为 $D$ 的固定大小向量，称为 token。
- $h_t$：时间 $t$ 的 hidden state（隐藏状态），大小为 $M$ 的记忆向量，概括此前时间步。
- $o_t$：时间 $t$ 的输出，即预测向量，通常维度为 $O$。

At time $t$, shared weights process the current token and previous hidden state:

在时间 $t$，共享权重处理当前 token 与前一隐藏状态：

$$h_t=A(x_tW_x+h_{t-1}W_h+b_h),$$

$$o_t=A(h_tW_o+b_o),$$

where $A$ is an activation function such as sigmoid, Tanh, or ReLU. If $x_t\in\mathbb{R}^{1\times D}$ and $h_t\in\mathbb{R}^{1\times M}$, the recurrent cell has $D\times M+M\times M+M$ parameters for $W_x,W_h,b_h$, excluding the output variables.

其中 $A$ 是 sigmoid、Tanh 或 ReLU 等激活函数。若 $x_t\in\mathbb{R}^{1\times D}$、$h_t\in\mathbb{R}^{1\times M}$，则不计输出层时，RNN 单元中 $W_x,W_h,b_h$ 的参数数量为 $D\times M+M\times M+M$。

**RNN types / RNN 类型**

1. One-to-one: an ordinary neural network.
2. One-to-many: image captioning.
3. Many-to-one: sentiment analysis.
4. Many-to-many, sequence then output: language translation after processing the full sentence.
5. Many-to-many, input and output at every step: labeling frames in a video or tasks that need not wait for the full sequence.

1. 一对一：普通神经网络。
2. 一对多：图像描述生成。
3. 多对一：情感分析。
4. 多对多、先完整输入后输出：处理完整句子后进行语言翻译。
5. 多对多、每步都有输入输出：视频帧标注，或不需要等待完整序列的任务。

The initial hidden state $h_0$ may be all zeros, randomly sampled, or learned.

初始隐藏状态 $h_0$ 可以全为 0、从随机分布采样，或作为可学习参数。

### Backpropagation through time / 时间反向传播

The backward algorithm for RNNs is Backpropagation Through Time (BPTT). Its cost depends strongly on sequence length. With two time steps and scalar variables, the forward pass is

RNN 的反向算法称为 Backpropagation Through Time（BPTT，时间反向传播）。其计算成本强烈依赖序列长度。以两个时间步、所有变量为标量为例，前向传播为

$$y_1=x_1W_x+h_0W_h+b_h,\quad h_1=A_1(y_1),$$

$$y_2=x_2W_x+h_1W_h+b_h,\quad h_2=A_2(y_2),$$

$$y_3=h_2W_o+b_o,\quad o=A_3(y_3).$$

The derivative with respect to the recurrent weight contains repeated factors of $W_h$:

关于循环权重的导数包含重复出现的 $W_h$ 因子：

$$\frac{\partial o}{\partial W_h}
=\frac{\partial A_3(y_3)}{\partial y_3}W_o
\left[\frac{\partial A_2(y_2)}{\partial y_2}W_h
\left(\frac{\partial A_1(y_1)}{\partial y_1}h_0\right)+h_1\right].$$

When the recurrent matrix has eigenvalues below 1, the gradient shrinks through time and vanishes; if eigenvalues exceed 1, it explodes. Possible solutions include regularizing the recurrent matrix toward an orthogonal matrix or clipping gradients.

当循环矩阵特征值小于 1 时，梯度随时间传播而变小，产生梯度消失；特征值大于 1 时，梯度会爆炸。可能的解决方法包括用正则化使循环矩阵接近正交矩阵，或裁剪梯度。

Vanilla RNNs also have limited capacity because they use only a few shared weight matrices, and they mainly retain short-term context, making long-context tasks such as translation difficult.

Vanilla RNN 还存在容量有限的问题，因为它只使用少数共享权重矩阵；并且主要保留短期上下文，因此语言翻译等长上下文任务很困难。

## VI.2 Long Short-Term Memory (LSTM) / 长短期记忆网络

LSTMs change the internal RNN logic by using gates for past and current information and adding a skip-like cell-state path. They address vanishing gradients and capture long-term dependencies more effectively.

LSTM 通过为过去和当前信息设置门，并引入类似 skip connection 的 cell state 路径，改变 RNN 单元内部逻辑。它能缓解梯度消失，更有效地捕获长期依赖。

## VI.3 LSTM Gates Explanation / LSTM 门机制

### VI.3.a Components of LSTM / LSTM 组成部分

- **Cell state $C_t$:** runs through the sequence with mostly linear interactions, allowing information to flow with little change. It can be updated or reset by gates and has the same shape as $h_t$.
- **Hidden state $h_t$:** output of the LSTM cell at time $t$ and an input to the next time step.

- **Cell state $C_t$：**沿整个序列传递，主要进行线性运算，使信息可以少受改变地流动；门可以更新或重置它，其形状与 $h_t$ 相同。
- **Hidden state $h_t$：**时间 $t$ 的 LSTM 单元输出，也是下一时间步输入的一部分。

### VI.3.b Gates in LSTM / LSTM 中的门

LSTMs use three main gates and a candidate state.

LSTM 使用三个主要门和一个候选状态。

- **Forget gate:**

  $$f_t=\sigma(h_{t-1}W_{fh}+x_tW_{fx}+b_f).$$

  It decides which parts of $C_{t-1}$ to keep. A value of 1 means completely keep; 0 means completely forget.

  **遗忘门：**决定保留 $C_{t-1}$ 的哪些部分。值为 1 表示完全保留，0 表示完全遗忘。

- **Input gate:**

  $$i_t=\sigma(h_{t-1}W_{ih}+x_tW_{ix}+b_i).$$

  It controls how much new candidate information is added.

  **输入门：**控制加入多少新的候选信息。

- **Candidate state:**

  $$\widetilde{C}_t=\tanh(h_{t-1}W_{Ch}+x_tW_{Cx}+b_C).$$

  It generates candidate values in $[-1,1]$.

  **候选状态：**生成范围为 $[-1,1]$ 的候选值。

- **Output gate:**

  $$o_t=\sigma(h_{t-1}W_{oh}+x_tW_{ox}+b_o).$$

  It controls the next hidden state.

  **输出门：**控制下一个隐藏状态。

### VI.3.c LSTM cell update equations / LSTM 单元更新公式

Using $\odot$ for element-wise multiplication:

其中 $\odot$ 表示逐元素乘法：

$$C_t=f_t\odot C_{t-1}+i_t\odot\widetilde{C}_t,$$

$$h_t=o_t\odot\tanh(C_t).$$

The cell state keeps selected old information and adds selected candidate information. The hidden state is the output gate multiplied by the activated new cell state.

Cell state 保留选定的旧信息并加入选定的候选信息；hidden state 是输出门与新 cell state 激活值的逐元素乘积。

## VI.4 Transformers: Revolutionizing Neural Network Architectures / Transformer：革新的神经网络架构

Transformers are central to modern deep learning, especially NLP. Introduced by Vaswani et al. in 2017, they handle long-range dependencies and parallelize training without recurrence. A Transformer has an encoder-decoder structure; both are stacks of identical blocks containing multi-head self-attention, feed-forward networks, residual connections, and normalization.

Transformer 已成为现代深度学习，尤其是 NLP 的核心架构。它由 Vaswani 等人于 2017 年提出，能处理长距离依赖并并行训练，无需循环。Transformer 采用 encoder-decoder 结构，二者都是由相同块堆叠而成；块包含多头 self-attention、前馈网络、残差连接和归一化。

### VI.4.a Embedding Layer / 嵌入层

**Token embedding:** Transformer input consists of fixed-size token vectors, usually made using a preprocessed dictionary. The embedding layer maps tokens to dense vectors in a high-dimensional space; different token sizes are not allowed because the later matrix operations require fixed dimensions.

**Token embedding：**Transformer 输入由固定大小的 token 向量组成，通常由预处理 dictionary（词典）构造。嵌入层把 token 映射为高维空间中的稠密向量；不能使用不同大小的 token，因为后续矩阵运算要求固定维度。

**Positional encoding:** Unlike RNNs, Transformers do not process tokens sequentially, so order must be added explicitly. The original sinusoidal encoding is

**位置编码：**Transformer 不像 RNN 那样顺序处理 token，因此必须显式加入顺序信息。原始正弦位置编码为

$$\operatorname{PE}_{(\mathrm{pos},2i)}=\sin\left(\frac{\mathrm{pos}}{10000^{2i/d_{\mathrm{model}}}}\right),$$

$$\operatorname{PE}_{(\mathrm{pos},2i+1)}=\cos\left(\frac{\mathrm{pos}}{10000^{2i/d_{\mathrm{model}}}}\right).$$

The positional vector is added to the corresponding token embedding before the encoder.

位置向量在输入 encoder 前加到对应 token embedding 上。

### VI.4.b Attention Mechanisms / 注意力机制

Self-attention lets the model focus on different parts of a sequence when representing a token.

Self-attention（自注意力）让模型在表示某个 token 时关注序列的不同部分。

**Scaled dot-product attention / 缩放点积注意力**

$$\operatorname{Attention}(Q,K,V)=\operatorname{Softmax}\left(\frac{QK^\mathsf{T}}{\sqrt{d_k}}\right)V,$$

where $Q$ is query, $K$ key, $V$ value, and $d_k$ the key dimension. Dividing by $\sqrt{d_k}$ prevents very large activations and exploding gradients. Softmax normalizes weights to $[0,1]$ and makes large weights larger and small weights smaller.

其中 $Q$ 是 query，$K$ 是 key，$V$ 是 value，$d_k$ 是 key 维度。除以 $\sqrt{d_k}$ 可以防止激活过大和梯度爆炸。Softmax 将权重归一化到 $[0,1]$，并增强大权重、压低小权重。

**Multi-head attention / 多头注意力**

Multi-head attention attends to multiple representation subspaces. Each token is split into heads, each head uses its own smaller matrices and computes attention independently; results are concatenated and linearly transformed. A tensor of shape $(N,C,D)$ can be reshaped to $(N,C,D/\text{head-size},\text{head-size})$ and reshaped back to $(N,C,D)$ after attention.

多头注意力同时关注多个表示子空间。每个 token 被分成多个 head，每个 head 使用自己的较小矩阵独立计算注意力；结果再拼接并线性变换。形状为 $(N,C,D)$ 的张量可重塑为 $(N,C,D/\text{head-size},\text{head-size})$，注意力后再重塑回 $(N,C,D)$。

### VI.4.c Encoder / 编码器

The encoder is a stack of $N$ identical blocks. Each block contains:

Encoder 是 $N$ 个相同块的堆叠。每个块包含：

- Self-attention, which weights the importance of tokens relative to one another.
- A position-wise fully connected feed-forward network applied independently to each position.

- Self-attention，根据 token 之间的关系衡量重要性。
- position-wise fully connected feed-forward network（逐位置全连接前馈网络），对每个位置独立应用。

Each sub-layer has a residual connection followed by LayerNorm:

每个子层都带有残差连接，之后应用 LayerNorm：

$$\operatorname{LayerNorm}(x+\operatorname{Sublayer}(x)).$$

Normalization is essential because self-attention itself does not provide nonlinearity or normalization and can produce exploding values or gradients.

归一化很重要，因为 self-attention 本身不提供非线性或归一化，可能产生爆炸的数值或梯度。

### VI.4.d Decoder / 解码器

The decoder also contains $N$ identical blocks, with an additional sub-layer:

Decoder 也包含 $N$ 个相同块，但多一个子层：

- **Masked self-attention:** prevents position $i$ from attending to future tokens, so predictions depend only on earlier known outputs and the decoder cannot simply copy its input.
- **Encoder-decoder attention:** attends to encoder output. If decoder query $q\in\mathbb{R}^{K\times M}$ and encoder keys/values $k,v\in\mathbb{R}^{N\times M}$, then the output has shape $K\times M$.
- After decoder blocks, each sequence produces a matrix of shape $N\times C$, where $N$ is sequence length and $C$ is target-dictionary class count for CE.

- **Masked self-attention：**阻止位置 $i$ 关注未来 token，使预测只能依赖已知的更早输出，防止 decoder 直接复制输入。
- **Encoder-decoder attention：**关注 encoder 输出。若 decoder query $q\in\mathbb{R}^{K\times M}$、encoder key/value $k,v\in\mathbb{R}^{N\times M}$，输出形状为 $K\times M$。
- 经过 decoder 块后，每个序列产生形状为 $N\times C$ 的矩阵，其中 $N$ 是序列长度，$C$ 是 CE 的目标词典类别数。

## VI.5 Questions / 题目

1. Give two RNN drawbacks other than exploding or vanishing gradients.
2. How does LSTM solve the vanishing-gradient problem in RNNs?
3. Is ReLU a good replacement for sigmoid in an LSTM input gate?
4. **Transformers:**
   - Can embeddings have different sizes?
   - Can encoder and decoder accept sequences of different lengths?
   - If encoder output is $X_e\in\mathbb{R}^{N\times M}$ and decoder output is $X_d\in\mathbb{R}^{K\times M}$, what is cross-attention output shape?
   - Is next-token prediction classification or regression?
   - Why is self-attention prone to exploding gradients, and how does the original architecture address this?
   - Why is positional encoding needed for Transformers but not in the same way for RNNs?

**中文：**请给出 RNN 的两个非梯度问题；解释 LSTM 如何解决梯度消失；判断输入门是否适合用 ReLU；并回答 Transformer 的嵌入尺寸、序列长度、交叉注意力输出形状、任务类型、梯度稳定性与位置编码问题。

## VI.6 Answers / 参考答案

1. Vanilla RNNs have too few parameters and therefore insufficient capacity; they retain only short-term memory and cannot capture context far away in a sequence.

   Vanilla RNN 参数少、容量不足；只有短期记忆，无法捕获序列中相距很远的上下文。

2. LSTM introduces the cell state, a gradient highway analogous to a skip connection.

   LSTM 引入 cell state，为梯度提供类似 skip connection 的高速通道。

3. No. Sigmoid is bounded in $[0,1]$ and controls both what information passes and its magnitude. ReLU is unbounded, removes this gating behavior, and can cause numerical instability.

   不推荐。Sigmoid 的范围是 $[0,1]$，可以控制信息是否通过以及通过的幅度；ReLU 无上界，会失去这种门控行为，还可能造成数值不稳定。

4. **Transformers:**
   - No. Fully connected layers inside the Transformer expect a fixed embedding size.
   - Yes. A sequence of embeddings is processed like a batch of tokens, and cross-attention handles different sequence lengths.
   - Let $q=X_d$, $k=X_e$, and $v=X_e$. Then
     $$qk^\mathsf{T}v:(K\times M)(M\times N)(N\times M)=K\times M.$$
   - Next-token prediction is classification because each vocabulary word is a class.
   - Attention can produce large values and gradients; the $1/\sqrt{d_k}$ scaling and LayerNorm stabilize it.
   - Transformers process tokens in parallel, and attention scores are permutation-invariant. Positional encoding adds time/order information that RNNs obtain from sequential processing.

   **Transformer：**嵌入维度必须固定，因为内部 FC 层要求固定维度；序列长度可以不同，交叉注意力可以处理不同长度。令 $q=X_d,k=X_e,v=X_e$，输出形状为 $K\times M$。下一个 token 预测是分类，因为词典中的每个词都是一个类别。缩放因子和 LayerNorm 抑制注意力产生过大数值和梯度。Transformer 并行处理 token，注意力分数对排列不敏感，因此需要位置编码补充顺序信息，而 RNN 通过顺序处理天然获得该信息。

---

# VII Appendix / 附录

## VII.1 Multidimensional derivatives / 多维导数

### VII.1.a Affine layer / 仿射层

The affine layer is

仿射层为

$$Y=XW+b,$$

with

其中

$$X\in\mathbb{R}^{N\times D},\qquad W\in\mathbb{R}^{D\times M},\qquad b\in\mathbb{R}^{1\times M}.$$

The one-dimensional special case is the line equation $y=ax+b$.

一维特殊情况就是直线方程 $y=ax+b$。

In the affine layer, $X$ is the input, usually a batch of input elements such as images. In some applications, such as style transfer, $X$ can also be optimized by backpropagation. $X$ is also the output of the previous network layer.

在仿射层中，$X$ 是输入，通常表示一批输入，例如图像。在 style transfer 等应用中，$X$ 也可以通过反向传播优化。$X$ 同时也是上一网络层的输出。

For a grayscale MNIST image of shape $1\times8\times8$, the affine layer flattens it into a row of $X$. For a batch of two images, each row has the 64 pixels in a consistent order. For RGB images, flatten channel by channel as well. The exact order is not important, but it must be identical for all examples so that weights correspond to the same input entries.

对于形状为 $1\times8\times8$ 的灰度 MNIST 图像，仿射层把它展平为 $X$ 中的一行。两个图像组成的 batch 中，每行包含按固定顺序排列的 64 个像素。RGB 图像也应逐通道展平。具体顺序不重要，但所有样本必须一致，以保证权重对应正确输入。

The matrix $W$ is the coefficient matrix. In a learning model it contains learnable weights updated by backpropagation. If rows of $X$ are input instances, columns of $W$ contain the weights connecting all input neurons to one output neuron.

矩阵 $W$ 是系数矩阵。在学习模型中，它包含通过反向传播更新的可学习权重。如果 $X$ 的每一行表示一个输入实例，那么 $W$ 的每一列就是连接所有输入神经元与一个输出神经元的权重。

Strictly speaking, an affine function is not linear because it does not satisfy both

严格来说，仿射函数不是线性函数，因为它不同时满足

$$f(x+y)=f(x)+f(y),\qquad f(ax)=af(x).$$

Another common notation is the column-vector form

另一个常见写法是列向量形式

$$y=Wx+b,$$

which is equivalent to the row-vector form after transposition:

它与行向量形式等价，只是进行了转置：

$$y^\mathsf{T}=(Wx+b)^\mathsf{T}=x^\mathsf{T}W^\mathsf{T}+b^\mathsf{T}.$$

### VII.1.b Derivatives / 导数

For a scalar-valued function $f$:

对于标量值函数 $f$：

- If $f:\mathbb{R}\to\mathbb{R}$ and $x\in\mathbb{R}$, then $\partial f/\partial x\in\mathbb{R}$.
- If $f:\mathbb{R}^n\to\mathbb{R}$ and $x\in\mathbb{R}^n$, then the gradient is

  $$\frac{\partial f}{\partial x}=\begin{bmatrix}\partial f/\partial x_1&\cdots&\partial f/\partial x_n\end{bmatrix}^{\mathsf{T}}\in\mathbb{R}^n.$$

- If $f:\mathbb{R}^{n\times m}\to\mathbb{R}$ and $X\in\mathbb{R}^{n\times m}$, then

  $$\frac{\partial f}{\partial X}=\begin{bmatrix}
  \partial f/\partial x_{1,1}&\cdots&\partial f/\partial x_{1,m}\\
  \vdots&\ddots&\vdots\\
  \partial f/\partial x_{n,1}&\cdots&\partial f/\partial x_{n,m}
  \end{bmatrix}\in\mathbb{R}^{n\times m}.$$

- If $f:\mathbb{R}^{n}\to\mathbb{R}^{m}$, the derivative is the Jacobian:

  $$\frac{\partial f}{\partial x}=\begin{bmatrix}
  \partial f_1/\partial x_1&\cdots&\partial f_1/\partial x_n\\
  \vdots&\ddots&\vdots\\
  \partial f_m/\partial x_1&\cdots&\partial f_m/\partial x_n
  \end{bmatrix}\in\mathbb{R}^{m\times n}.$$

如果输入是行向量，Jacobian 的写法会相应转置。梯度是标量值可微函数相对于向量或矩阵输入的导数；Jacobian 则是向量值函数相对于向量输入的导数。

Neural networks may accept tensors of any shape but ultimately produce a scalar loss $L\in\mathbb{R}$. Backpropagation therefore treats one layer at a time. For a toy network

神经网络可以接收任意形状的张量，但最终输出标量损失 $L\in\mathbb{R}$。因此反向传播一次只处理一层。对 toy network

```text
Affine() -> ReLU() -> Affine() -> Sigmoid() -> Loss()
```

the chain rule for the current affine weight matrix $W$ can be written as

当前仿射层权重矩阵 $W$ 的链式法则可写为

$$\frac{\partial L}{\partial W}=
\frac{\partial L}{\partial\sigma(Y)}\oplus
\frac{\partial\sigma(Y)}{\partial Y}\oplus
\frac{\partial Y}{\partial W},$$

where $\oplus$ denotes ordinary multiplication in scalar calculus and the appropriate multidimensional operation in tensor calculus. The first factor is the upstream gradient, often called `dout`, already computed by later layers.

其中 $\oplus$ 在标量微积分中表示普通乘法，在张量微积分中表示相应的多维运算。第一项是 upstream gradient（上游梯度），通常称为 `dout`，由后续层先计算得到。

For one learnable scalar $w_{u,v}$ used to produce matrix $Y$,

对于产生矩阵 $Y$ 的某个可学习标量 $w_{u,v}$，

$$\frac{\partial L}{\partial w_{u,v}}=
\sum_i\sum_j\frac{\partial L}{\partial y_{i,j}}
\frac{\partial y_{i,j}}{\partial w_{u,v}}.$$

This is the “divide and conquer” view: each matrix entry's derivative is scalar, and each neuron collects all upstream contributions that passed through it.

这就是“分而治之”的观点：矩阵每个元素的导数都是标量，每个神经元收集前向传播中经过它的所有上游梯度贡献。

### VII.1.c Stanford article example / Stanford 文章示例

Let

设

$$X=\begin{bmatrix}x_{1,1}&x_{1,2}\\x_{2,1}&x_{2,2}\end{bmatrix},\qquad
W=\begin{bmatrix}w_{1,1}&w_{1,2}&w_{1,3}\\w_{2,1}&w_{2,2}&w_{2,3}\end{bmatrix},$$

and $Y=XW$. Then

并令 $Y=XW$，则

$$Y=\begin{bmatrix}
x_{1,1}w_{1,1}+x_{1,2}w_{2,1}&x_{1,1}w_{1,2}+x_{1,2}w_{2,2}&x_{1,1}w_{1,3}+x_{1,2}w_{2,3}\\
x_{2,1}w_{1,1}+x_{2,2}w_{2,1}&x_{2,1}w_{1,2}+x_{2,2}w_{2,2}&x_{2,1}w_{1,3}+x_{2,2}w_{2,3}
\end{bmatrix}.$$

Given scalar loss $L(Y)$, we want $\partial L/\partial X$ and $\partial L/\partial W$. The gradient $\partial L/\partial Y$ has the same shape as $Y$:

给定标量损失 $L(Y)$，要求 $\partial L/\partial X$ 和 $\partial L/\partial W$。梯度 $\partial L/\partial Y$ 与 $Y$ 形状相同：

$$\frac{\partial L}{\partial Y}=\begin{bmatrix}
\partial L/\partial y_{1,1}&\partial L/\partial y_{1,2}&\partial L/\partial y_{1,3}\\
\partial L/\partial y_{2,1}&\partial L/\partial y_{2,2}&\partial L/\partial y_{2,3}
\end{bmatrix}.$$

The key results are

关键结果是

$$\frac{\partial L}{\partial W}=X^\mathsf{T}\frac{\partial L}{\partial Y},$$

$$\frac{\partial L}{\partial X}=\frac{\partial L}{\partial Y}W^\mathsf{T}.$$

These are valid because $L$ is scalar. Computing the full Jacobian of $Y=XW$ is unnecessary.

这些结果成立的关键是 $L$ 为标量，因此不需要计算 $Y=XW$ 的完整 Jacobian。

For the bias, write the broadcast mathematically as

对偏置项，数学上应将广播写为

$$Y=XW+\mathbf{1}_N b,$$

where $\mathbf{1}_N$ is an $N\times1$ column vector of ones. Thus

其中 $\mathbf{1}_N$ 是全 1 的 $N\times1$ 列向量。因此

$$\frac{\partial L}{\partial b}=\mathbf{1}_N^\mathsf{T}\frac{\partial L}{\partial Y},$$

which in NumPy is

在 NumPy 中为

```python
db = np.sum(dout, axis=0)
```

### VII.1.d Exercise / 练习

Consider a network consisting of `Affine()`, `Sigmoid()`, and `Loss()`, with

考虑由 `Affine()`、`Sigmoid()` 和 `Loss()` 组成的网络：

$$Y=XW,$$

$$\sigma(Y)=\begin{bmatrix}
\sigma(y_{1,1})&\sigma(y_{1,2})&\sigma(y_{1,3})\\
\sigma(y_{2,1})&\sigma(y_{2,2})&\sigma(y_{2,3})
\end{bmatrix}.$$

**1. Sigmoid gradient / Sigmoid 梯度**

For upstream gradient $\partial L/\partial\sigma$, the element-wise sigmoid derivative is

给定上游梯度 $\partial L/\partial\sigma$，逐元素 sigmoid 导数为

$$\frac{\partial\sigma}{\partial Y}=\sigma(Y)\odot(1-\sigma(Y)).$$

Therefore

因此

$$\frac{\partial L}{\partial Y}=\frac{\partial L}{\partial\sigma}\odot\sigma(Y)\odot(1-\sigma(Y)).$$

In code:

代码为：

```python
dY = dsigma * sigmoid_Y * (1 - sigmoid_Y)
```

**2. Numerical exercise / 数值练习**

Replace sigmoid with the element-wise function $f(Y)=Y^2$ and use

将 sigmoid 替换为逐元素函数 $f(Y)=Y^2$，并使用

$$X=\begin{bmatrix}0&1\\2&3\end{bmatrix},\qquad
W=\begin{bmatrix}1&1\\1&1\end{bmatrix}.$$

Then

于是

$$Y=XW=\begin{bmatrix}1&1\\5&5\end{bmatrix},$$

$$f(Y)=Y^2=\begin{bmatrix}1&1\\25&25\end{bmatrix}.$$

With

给定

$$L(f(Y))=\sum_i\sum_j f(y_{i,j}),$$

the results are:

结果为：

- **(a) Loss value / 损失值:**

  $$L=1+1+25+25=52.$$

- **(b) Gradient with respect to $f$ / 相对于 $f$ 的梯度:**

  $$\frac{\partial L}{\partial f}=\begin{bmatrix}1&1\\1&1\end{bmatrix}.$$

- **(c) Gradient with respect to $Y$ / 相对于 $Y$ 的梯度:** since $f(Y)=Y^2$,

  因为 $f(Y)=Y^2$，所以

  $$\frac{\partial f}{\partial Y}=2Y=\begin{bmatrix}2&2\\10&10\end{bmatrix},$$

  $$\frac{\partial L}{\partial Y}=\frac{\partial L}{\partial f}\odot\frac{\partial f}{\partial Y}=\begin{bmatrix}2&2\\10&10\end{bmatrix}.$$

- **(d) Gradient with respect to $X$ / 相对于 $X$ 的梯度:**

  $$\frac{\partial L}{\partial X}=\frac{\partial L}{\partial Y}W^\mathsf{T}
  =\begin{bmatrix}2&2\\10&10\end{bmatrix}
  \begin{bmatrix}1&1\\1&1\end{bmatrix}
  =\begin{bmatrix}4&4\\20&20\end{bmatrix}.$$

- **(e) Gradient with respect to $W$ / 相对于 $W$ 的梯度:**

  $$\frac{\partial L}{\partial W}=X^\mathsf{T}\frac{\partial L}{\partial Y}
  =\begin{bmatrix}0&2\\1&3\end{bmatrix}
  \begin{bmatrix}2&2\\10&10\end{bmatrix}
  =\begin{bmatrix}20&20\\32&32\end{bmatrix}.$$

The general affine-layer identities used are

所使用的一般仿射层恒等式为

$$\frac{\partial L}{\partial X}=\frac{\partial L}{\partial Y}W^\mathsf{T},\qquad
\frac{\partial L}{\partial W}=X^\mathsf{T}\frac{\partial L}{\partial Y},\qquad
\frac{\partial L}{\partial b}=\mathbf{1}_N^\mathsf{T}\frac{\partial L}{\partial Y}.$$

---

## End of notes / 讲义结束


