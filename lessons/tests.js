/* Lesson tests. Format: [question, correct answer, wrong1, wrong2, explanation]. Options are shuffled at run time. */
const T = (q, ok, w1, w2, why) => ({ q, o: [ok, w1, w2], a: 0, why });
const TESTS = {
  'what-is-ml': [
    T('Grouping customers into segments without any labels is…', 'Unsupervised learning', 'Supervised learning', 'Reinforcement learning', 'No answers are given, so the algorithm must discover structure itself.'),
    T('Which setting has a few labelled and many unlabelled examples?', 'Semi-supervised learning', 'Unsupervised learning', 'Supervised learning', 'That mix is exactly what semi-supervised learning uses.'),
    T('An agent that maximises reward through trial and error is doing…', 'Reinforcement learning', 'Supervised learning', 'Clustering', 'RL learns from rewards rather than from labelled examples.')],
  'data-features': [
    T('Each row of a dataset is usually called a…', 'Sample', 'Feature', 'Label', 'Rows are samples (examples); columns are features.'),
    T('One-hot encoding turns a category into…', 'A vector with a single 1 and the rest 0', 'The integers 1, 2, 3', 'A probability', 'It avoids implying a false order between categories.'),
    T('When predicting species from petal size, petal size is the…', 'Feature', 'Label', 'Cluster', 'Inputs are features; the thing predicted is the label.')],
  'overfitting': [
    T('Why do we keep a separate test set?', 'To estimate performance on unseen data', 'To train the model faster', 'To add noise', 'Scoring on training data would reward memorising.'),
    T('Underfitting usually shows…', 'High error on both train and test data', 'Low train error but high test error', 'Zero error everywhere', 'The model is too simple to capture the pattern.'),
    T('Which does NOT help against overfitting?', 'Making the model much more complex', 'Collecting more data', 'Regularisation', 'More complexity increases the risk of memorising noise.')],
  'bias-variance': [
    T('Expected error decomposes into…', 'Bias² + variance + noise', 'Bias + noise only', 'Variance × bias', 'This is the standard decomposition.'),
    T('A very simple model with high error on both train and test data mostly suffers from…', 'Bias', 'Variance', 'Noise', 'It cannot represent the truth: systematic error.'),
    T('Bagging many trees mainly reduces…', 'Variance', 'Bias', 'The number of features', 'Averaging cancels out the sample-specific wiggles.')],
  'linreg': [
    T('MSE stands for…', 'Mean squared error', 'Maximum scaled error', 'Mean sum estimate', 'Average of squared differences between prediction and truth.'),
    T('The gradient-descent update for a weight is…', 'w ← w − η·gradient', 'w ← w + η·gradient', 'w ← w × gradient', 'We step against the gradient to lower the loss.'),
    T('A learning rate that is far too small leads to…', 'Very slow convergence', 'Divergence', 'Overfitting', 'Steps are tiny, so training crawls.')],
  'logreg': [
    T('The sigmoid function outputs values in…', '(0, 1)', '(−1, 1)', '(0, ∞)', 'That is why it can be read as a probability.'),
    T('The decision boundary at p = 0.5 corresponds to the score z =', '0', '1', '0.5', 'σ(0) = 0.5.'),
    T('Logistic regression is trained with…', 'Log loss (cross-entropy)', 'Gini impurity', 'Inertia', 'Log loss punishes confident wrong probabilities.')],
  'regularization': [
    T('Ridge regression penalises…', 'The sum of squared weights', 'The sum of absolute weights', 'The number of samples', 'L2 penalty = λ·Σw².'),
    T('A very large λ leads to…', 'Underfitting', 'Overfitting', 'A perfect fit', 'Weights are crushed toward zero and the model becomes too simple.'),
    T('Lasso is often used for…', 'Feature selection (sparse weights)', 'Clustering', 'Image resizing', 'L1 sets some weights exactly to zero.')],
  'scaling': [
    T('Standardisation gives each feature…', 'Mean 0 and standard deviation 1', 'A range of exactly [0, 1]', 'Zero variance', 'z = (x − mean) / std.'),
    T('Where should the scaling mean and std be computed?', 'On the training data only', 'On the test data', 'On the full dataset including test', 'Using test data would leak information.'),
    T('Unscaled features make gradient descent…', 'Zig-zag and converge slowly', 'Converge faster', 'Ignore the data', 'The loss landscape becomes a narrow canyon.')],
  'optimizers': [
    T('Adam combines…', 'Momentum with per-parameter adaptive step sizes', 'Trees with bagging', 'Clustering with PCA', 'It tracks both mean and squared gradients.'),
    T('A momentum coefficient β close to 1 means…', 'A long memory of past gradients', 'No memory at all', 'Random steps', 'Velocity changes slowly.'),
    T('On a narrow ravine, plain SGD tends to…', 'Zig-zag across the walls', 'Jump straight to the minimum', 'Stop immediately', 'The steep direction dominates the gradient.')],
  'knn': [
    T('The training phase of k-NN…', 'Just stores the data (lazy learner)', 'Learns weights by backpropagation', 'Builds a tree', 'All work happens at prediction time.'),
    T('A large k tends to give…', 'A smoother boundary, with risk of underfitting', 'A jagged boundary', 'No change at all', 'More neighbours average out local noise.'),
    T('Why should features be scaled for k-NN?', 'Distances are dominated by large-scale features otherwise', 'To save disk space', 'To create labels', 'Euclidean distance is sensitive to scale.')],
  'naive-bayes': [
    T('In Bayes’ theorem the posterior is proportional to…', 'Prior × likelihood', 'Prior + likelihood', 'Likelihood ÷ prior', 'P(c|x) ∝ P(x|c)·P(c).'),
    T('Increasing the prior P(B) makes the model predict B…', 'More often', 'Less often', 'Never', 'The weighted B curve grows, so B wins over a larger region.'),
    T('Naive Bayes is a common choice for…', 'Text classification such as spam filtering', 'Image convolution', 'Q-learning', 'It is fast and works well with many sparse features.')],
  'decision-tree': [
    T('A decision tree chooses the split with…', 'The lowest weighted child impurity', 'The highest impurity', 'A random threshold', 'We want the purest children.'),
    T('A Gini value of 0.5 for two classes means…', 'A 50/50 mix', 'A pure node', 'An empty node', 'Gini = 2p(1−p) peaks at p = 0.5.'),
    T('A common way to reduce tree overfitting is…', 'Limiting the depth or pruning', 'Growing the tree deeper', 'Removing training data', 'Shallower trees cannot memorise noise.')],
  'svm': [
    T('The margin of an SVM is…', 'The width of the empty street between the classes', 'The number of support vectors', 'The learning rate', 'SVM maximises this width.'),
    T('A large C in a soft-margin SVM…', 'Penalises mistakes heavily (narrower margin)', 'Allows many mistakes', 'Removes the bias', 'C trades margin width against violations.'),
    T('The perceptron updates its weights when…', 'A point is misclassified', 'Every point is seen', 'Never', 'It is a mistake-driven algorithm.')],
  'random-forest': [
    T('A bootstrap sample is made by…', 'Drawing rows with replacement', 'Drawing rows without replacement', 'Choosing only features', 'Some rows repeat, others are left out.'),
    T('A random forest predicts by…', 'Majority vote (or average) over trees', 'Using only the last tree', 'Using the largest tree', 'Averaging reduces variance.'),
    T('Choosing random features at each split makes the trees…', 'More different from one another', 'Identical', 'Deeper', 'Diversity is what makes averaging effective.')],
  'gradient-boosting': [
    T('Boosting trains its models…', 'Sequentially, each fixing the previous errors', 'In parallel and independently', 'Without data', 'Each new model targets the residuals.'),
    T('A smaller learning rate usually needs…', 'More boosting rounds', 'Fewer boosting rounds', 'No rounds', 'Each correction is smaller.'),
    T('A decision stump is…', 'A tree with a single split', 'A forest', 'A neuron', 'It is the classic weak learner.')],
  'kmeans': [
    T('K-means stops when…', 'Assignments no longer change', 'Inertia reaches 1', 'K reaches 0', 'Then the centroids stop moving.'),
    T('The elbow method helps you choose…', 'The number of clusters K', 'The learning rate', 'The tree depth', 'Look for the bend in the inertia curve.'),
    T('K-means is a poor fit for…', 'Crescent-shaped clusters', 'Round, compact blobs', 'Small datasets', 'It assumes roughly spherical clusters.')],
  'hierarchical': [
    T('Agglomerative clustering works…', 'Bottom-up by merging the closest clusters', 'Top-down by splitting', 'Randomly', 'It starts with every point alone.'),
    T('Complete linkage measures the distance between clusters as…', 'The farthest pair of points', 'The nearest pair of points', 'The centroid distance only', 'It tends to give compact clusters.'),
    T('Cutting a dendrogram at a lower height gives…', 'More clusters', 'Fewer clusters', 'The same clusters', 'Fewer merges are allowed below the cut.')],
  'dbscan': [
    T('Does DBSCAN need the number of clusters in advance?', 'No, it finds them from density', 'Yes, always', 'Only for noise', 'It uses ε and minPts instead of K.'),
    T('A core point has…', 'At least minPts neighbours within ε', 'No neighbours', 'Exactly one neighbour', 'That is the density criterion.'),
    T('A key strength of DBSCAN is…', 'Arbitrary shapes and outlier detection', 'Needs equal densities', 'Needs labels', 'It can follow crescents and flag noise.')],
  'pca': [
    T('Principal components are…', 'Orthogonal directions of maximum variance', 'Random axes', 'Cluster centres', 'PC1 captures the most variance, PC2 the most remaining.'),
    T('Before PCA you should usually…', 'Centre (and often scale) the features', 'Add labels', 'Shuffle the labels', 'PCA is sensitive to feature scale.'),
    T('Keeping only the first principal component reduces…', 'The number of dimensions', 'The number of samples', 'The number of labels', 'It compresses each point to one number.')],
  'label-spreading': [
    T('Labels spread through the data along…', 'Chains of nearby points', 'Random points', 'The largest values', 'Closeness is what carries the label.'),
    T('A risk of label spreading is…', 'A wrong label can flow across a noisy bridge between clusters', 'It needs a GPU', 'It ignores unlabelled data', 'It relies on the cluster assumption holding.'),
    T('Semi-supervised learning is most useful when…', 'Labels are scarce but unlabelled data is plentiful', 'All data is labelled', 'There is no data', 'It exploits cheap unlabelled data.')],
  'self-training': [
    T('Pseudo-labels are…', 'Labels predicted by the model and then treated as true', 'Labels from a human expert', 'Random labels', 'They let the model teach itself.'),
    T('Which predictions should be turned into pseudo-labels first?', 'The high-confidence ones', 'The lowest-confidence ones', 'All of them equally', 'Confident predictions are more likely correct.'),
    T('Self-training can fail when…', 'Early wrong predictions reinforce themselves', 'The data is unlabelled', 'k is odd', 'This is confirmation bias.')],
  'neuron': [
    T('A neuron’s weighted sum is…', 'z = w·x + b', 'z = w ÷ x', 'z = x²', 'Inputs times weights, plus a bias.'),
    T('ReLU(−2) equals…', '0', '−2', '2', 'ReLU(z) = max(0, z).'),
    T('Changing the bias of a neuron…', 'Shifts its decision boundary', 'Changes the learning rate', 'Changes the data', 'The line z = 0 slides without rotating.')],
  'backprop': [
    T('Backpropagation is based on…', 'The chain rule', 'Bayes’ rule', 'The pigeonhole principle', 'Gradients are passed backwards through the layers.'),
    T('After the gradients are computed we…', 'Update the weights against the gradient', 'Delete neurons', 'Shuffle the data', 'w ← w − η·∂L/∂w.'),
    T('The forward pass computes…', 'The predictions and the loss', 'The gradients', 'The clusters', 'Gradients come in the backward pass.')],
  'playground': [
    T('Adding hidden layers or neurons mainly increases…', 'Model capacity', 'Dataset size', 'Noise', 'More parameters can represent more complex functions.'),
    T('Low training loss but high test loss indicates…', 'Overfitting', 'Underfitting', 'A perfect model', 'The network memorised the training points.'),
    T('The XOR problem requires…', 'A hidden layer', 'Only one neuron', 'No weights', 'XOR is not linearly separable.')],
  'convolution': [
    T('A feature map is…', 'The output produced by sliding a kernel over the image', 'The input image', 'A label', 'Each position gives one number.'),
    T('Max-pooling…', 'Keeps the strongest response in each block', 'Averages blindly', 'Adds noise', 'It shrinks the map and adds shift tolerance.'),
    T('In a CNN the kernel values are…', 'Learned by backpropagation', 'Always fixed by hand', 'Always random', 'That is what makes CNNs powerful.')],
  'confusion': [
    T('Precision equals…', 'TP / (TP + FP)', 'TP / (TP + FN)', 'TN / all', 'Of the predicted positives, how many are right.'),
    T('Recall equals…', 'TP / (TP + FN)', 'TP / (TP + FP)', 'FP / (FP + TN)', 'Of the real positives, how many were found.'),
    T('Raising the decision threshold typically…', 'Raises precision and lowers recall', 'Lowers both', 'Raises recall', 'Fewer, more confident positive predictions.')],
  'roc': [
    T('An AUC of 0.5 means…', 'Random guessing', 'Perfect classification', 'Always correct', 'The curve lies on the diagonal.'),
    T('The axes of an ROC curve are…', 'True-positive rate vs false-positive rate', 'Precision vs recall', 'Loss vs epoch', 'Each threshold gives one (FPR, TPR) point.'),
    T('AUC equals the probability that…', 'A random positive scores higher than a random negative', 'Accuracy is 50%', 'The threshold is 0.5', 'It is a ranking-quality measure.')],
  'cross-validation': [
    T('In K-fold cross-validation each fold is used as the test set…', 'Exactly once', 'K times', 'Never', 'Every point is tested exactly once.'),
    T('Cross-validation is mainly used to…', 'Compare models and tune hyperparameters', 'Collect more data', 'Add features', 'It gives a more reliable performance estimate.'),
    T('To avoid leakage, scalers should be fitted…', 'Inside each training fold', 'On all the data first', 'On the test fold only', 'Test information must never influence training.')],
  'qlearning': [
    T('Q(s, a) estimates…', 'The expected future reward of taking action a in state s', 'The class of an image', 'The variance of the data', 'It guides the agent’s choices.'),
    T('A discount γ close to 0 makes the agent…', 'Short-sighted (cares about immediate reward)', 'Far-sighted', 'Random', 'Future rewards are almost ignored.'),
    T('With ε = 1 in ε-greedy the agent…', 'Always acts randomly', 'Always acts greedily', 'Never moves', 'ε is the probability of exploring.')]
};
