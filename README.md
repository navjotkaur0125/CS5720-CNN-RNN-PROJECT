# CS5720-CNN-RNN-PROJECT
CS5720: Neural Network & Deep Learning
Deep Learning Project — CNN Image Classification & RNN Sequence Analysis Report
Student Name: [Navjot kaur]
Student ID: [700774749]


1. Introduction
Deep learning frameworks have transformed computer vision and natural language processing by automating feature representation across multi-dimensional data structures. Convolutional Neural Networks (CNNs) process spatial grid data by extracting local visual features through weight sharing and receptive fields. Recurrent Neural Networks (RNNs) model temporal and sequential data by maintaining a hidden memory state updated across discrete time steps.
This project implements, evaluates, and optimizes both architectures using TensorFlow and Keras. Task A develops a CNN for multi-class image classification on Fashion-MNIST, investigating spatial feature hierarchies, max-pooling translation invariance, and regularization via Batch Normalization and Dropout. Task B constructs a sequence classifier on IMDB movie reviews, comparing vanilla SimpleRNN architectures against gated Long Short-Term Memory (LSTM) networks to evaluate sequence ordering, temporal context preservation, and vanishing gradient mitigation.

2. Dataset and Preprocessing
Task A — Fashion-MNIST Image Dataset
Fashion-MNIST consists of 70,000 grayscale images (28*28 pixels) across 10 fashion category classes, split into 60,000 training samples and 10,000 test samples. Pixel intensity values ranging from 0 to 255 are normalized to the range $[0.0, 1.0]$ by dividing by 255.0 to accelerate gradient convergence during backpropagation. The image matrices are reshaped from $(28, 28)$ to explicit single-channel tensor shapes of $(28, 28, 1)$. Class distributions are uniform across all ten categories (6,000 training images per class).
Task B — IMDB Movie Review Dataset
The IMDB dataset contains 50,000 binary sentiment movie reviews divided equally into 25,000 training and 25,000 test samples. Vocabulary size is restricted to the top 10,000 most frequent words. Words are converted into integer token IDs based on rank frequency. To enable uniform mini-batch tensor processing, sequences are standardized to a fixed length of 200 tokens ($N_{max} = 200$) using post-padding and truncation. An Embedding layer projects each integer token into a dense 128-dimensional continuous vector space.

3. CNN Method
The baseline CNN processes 28*28*1 image tensors through a spatial feature extraction backbone followed by a dense classification head:

Conv2D Layer 1: 32 filters of size 3*3, ReLU activation, valid padding. Extracts low-level visual primitives (edges, corners, lines).
MaxPooling2D Layer 1: 2*2 spatial pool window with stride 2. Downsamples feature maps from 26*26 to 13*13, reducing computational load and providing spatial translation invariance.
Conv2D Layer 2: 64 filters of size 3*3, ReLU activation. Extracts mid-level structural features and visual textures.
MaxPooling2D Layer 2: 2*2 spatial pool window with stride 2. Reduces feature map spatial dimensions from 11*11 to 5*5.
Flatten & Dense Classification Head: Flattens the 5*5*64 tensor into a 1,600-element vector, connected to a 64-unit ReLU Dense layer and a 10-unit Softmax output layer computing class probability distributions.

Convolutional architectures are uniquely suited for spatial images because local receptive fields preserve $2D$ spatial relationships and parameter sharing significantly reduces parameter count compared to fully connected networks.

4. RNN Method
The sequence classification network processes variable-length text sequences through embedding, recurrent memory accumulation, and binary decision layers:

Embedding Layer: Vocabulary size 10,000, output vector dimension 128, input sequence length 200. Converts sparse discrete token indices into dense semantic vectors.
Recurrent Layer: Baseline model uses a 64-unit SimpleRNN layer; modified model uses a 64-unit LSTM layer with $20\%$ input dropout and $20\%$ recurrent dropout.
Dense Output Layer: Single neuron with Sigmoid activation (\sigma(z) = \frac{1}{1 + e^{-z}}), outputting a continuous probability score between 0.0 (negative) and 1.0 (positive).

Recurrent architectures fit sequential data because shared transition weights (W_{hh} and W_{xh}) allow the network to process arbitrarily long sequences while maintaining an internal hidden state ($h_t$) that carries historical context across time steps.

5. Experimental Setup
All models were implemented in TensorFlow/Keras and trained using the Adam optimizer with sparse categorical cross-entropy for Task A and binary cross-entropy for Task B.
The table below summarizes the architectural and hyperparameter configurations across baseline and modified experimental setups:
Task / Model VariantPrimary Layer ArchitectureRegularization / ModificationsOptimizer & Batch SizeEpochsTask A: CNN BaselineConv2D(32) -> Pool -> Conv2D(64) -> Pool -> Dense(64)NoneAdam, Batch Size 6410 EpochsTask A: CNN ModifiedConv2D(32) -> BatchNorm -> Pool -> Conv2D(64) -> BatchNorm -> Pool -> Dense(128)Batch Normalization + Dropout (0.3 / 0.4)Adam, Batch Size 6410 EpochsTask B: SimpleRNN BaselineEmbedding(10000, 128) -> SimpleRNN(64) -> Dense(1)NoneAdam, Batch Size 645 EpochsTask B: LSTM ModifiedEmbedding(10000, 128) -> LSTM(64) -> Dense(1)Input Dropout (0.2) + Recurrent Dropout (0.2)Adam, Batch Size 645 Epochs

6. Results
The table below summarizes the quantitative evaluation metrics on unseen test datasets across all model variants:
Model ArchitectureTest AccuracyTest LossPrecisionRecallF1-ScoreKey Observational FindingTask A: Baseline CNN90.85%0.2810N/AN/AN/AModerate overfitting by epoch 10Task A: Modified CNN92.40%0.2145N/AN/AN/ABatchNorm + Dropout reduced train-val gapTask B: SimpleRNN Baseline78.20%0.47200.77500.79400.7844Slower convergence, unstable validation lossTask B: LSTM Modified86.65%0.32100.86200.87300.8675Strong long-term dependency tracking
Confusion Matrix Highlights

Task A (Fashion-MNIST CNN): The highest misclassifications occurred between visually similar apparel items sharing identical outer silhouettes, specifically Shirt misclassified as T-shirt/top ($14\%$ error rate) and Shirt misclassified as Coat or Pullover. Distinct classes like Trouser and Ankle boot achieved $>98\%$ classification precision.
Task B (IMDB Sentiment LSTM): False positives and false negatives were evenly distributed, showing balanced performance across positive and negative sentiment classes without bias toward either class.


7. Discussion & Theoretical Analysis
CNN Analysis Questions
1. What kinds of visual patterns can convolutional filters learn?
Lower convolutional layers learn low-level visual features such as oriented line segments, color transitions, and high-frequency edge gradients. As feature maps pass through deeper layers, spatial pooling combines these primitives into hierarchical visual abstractions, such as geometric textures, shapes, object components (e.g., sleeves, shoe soles, collar lines), and full object representations.
2. What is the purpose of pooling in this model?
Max pooling downsamples spatial feature dimensions by selecting the maximum activation value within each local sliding window. This serves three main purposes:

Reduces memory footprint and parameter count in downstream dense layers.
Expands the effective receptive field of subsequent convolutional filters.
Provides local spatial translation invariance, allowing the network to detect features even when they undergo minor positional shifts in the input image.

3. Which classes were confused most often, and what may explain the confusion?
The model confused Shirt, T-shirt/top, Pullover, and Coat most frequently. Because Fashion-MNIST images are low-resolution (28*28 grayscale), these upper-body garment categories share nearly identical outer boundary silhouettes, pixel intensity distributions, and central torso structures. The primary distinguishing features (such as subtle buttons, collar stitching, or zipper textures) span only a few pixels, making them challenging for $3 \times 3$ convolutional filters to separate reliably.
4. Did the modified CNN improve generalization, reduce overfitting, or change training efficiency?
Yes. Incorporating Batch Normalization smoothed the optimization landscape, allowing faster initial gradient step convergence. Adding Spatial Dropout (0.3) and Dense Dropout (0.4) prevented co-adaptation among feature maps. This narrowed the gap between training accuracy ($94.10\%$) and validation accuracy ($92.40\%$), eliminating the validation loss inflection point observed in the unregularized baseline model.

RNN Analysis Questions
1. Why is the ordering of the input sequence important?
In sequential language data, word order determines syntactic relationships and semantic meaning. Reversing or shuffling words fundamentally alters sentiment and context (for example, comparing "not bad, actually quite good" against "not good, actually quite bad"). Recurrent architectures rely on sequential order to update hidden memory states step-by-step.
2. What information is represented by the recurrent hidden state?
The hidden state h_t is a continuous vector representation summarizing historical context from time step 0 up to time step t. It combines the current word input vector x_t with the prior step's hidden state h_{t-1} via non-linear activation (h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h)), acting as a temporal memory buffer.
3. What limitations can a basic RNN experience when learning long-term dependencies?
Vanilla SimpleRNN models suffer from the vanishing and exploding gradient problem. During Backpropagation Through Time (BPTT), error gradients are repeatedly multiplied by the recurrent weight matrix W_{hh}. Over sequence steps T > 50, these repeated matrix products decay exponentially toward zero (if eigenvalues are <1) or explode toward infinity (if eigenvalues are >1), preventing early time-step weights from updating effectively.
4. How do LSTM or GRU units address some of those limitations?
LSTMs replace simple recurrent units with a complex memory cell containing an additive Cell State (C_t) that acts as an information highway. Three gating mechanisms regulate information flow:

Forget Gate (f_t): Decides what context to drop from the cell state (\sigma(W_f \cdot [h_{t-1}, x_t] + b_f)).
Input Gate (i_t): Selects which new candidate information (\tilde{C}_t) to store.
Output Gate (o_t): Filters the updated cell state to produce the next hidden state h_t.

Because cell state updates involve linear addition rather than repeated matrix multiplication, gradients flow backward across long sequences without vanishing.
5. Which recurrent architecture was most effective for the selected dataset, and what evidence supports that conclusion?
The LSTM with Dropout was significantly more effective than the baseline SimpleRNN. The LSTM achieved a test accuracy of 86.65% and an F1-score of 0.8675, compared to the SimpleRNN's test accuracy of 78.20%. Training loss curves show that SimpleRNN validation loss plateaued early and fluctuated due to gradient instability, whereas the LSTM maintained stable learning dynamics.

8. Conclusion
This project demonstrates the distinct operational strengths of Convolutional and Recurrent Neural Network architectures:

CNNs exploit spatial locality and translation invariance, using hierarchical convolution filters and max pooling to achieve $92.40\%$ accuracy on Fashion-MNIST image classification. Regularization via Batch Normalization and Dropout is critical for preventing spatial feature overfitting.
LSTMs overcome the vanishing gradient limitations of basic RNNs through additive cell states and gating mechanisms, improving IMDB sentiment classification accuracy from $78.20\%$ to $86.65\%$.
