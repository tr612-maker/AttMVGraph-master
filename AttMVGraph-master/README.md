# AttMVGraph
AttMVGraph: Attention-Based Multimodal Fusion and Variational Graph Learning for SM–miRNA Association Prediction


## Framework
![framework](./framework.jpg)

## Overview 
Firstly, we combine topological similarity (via restarted random walks) with comprehensive node similarity to construct a network of SM-miRNA interactions and similarities.  
Then, FECA performs adaptive weighted fusion of multimodal features and supplements the association matrix with node similarity to enhance learning. Based on the fused features and adjacency, VGAE captures latent structure at the node and graph levels, generating expressive and interpretable embeddings.   
Finally, a DNN with DHNM uses the initial predictions to iteratively mine hard examples by score, thereby sharpening the decision boundary and improving robustness and accuracy.

## Data
Sm_similarity_dataset1.txt and Sm_similarity_dataset2.txt:SM comprehensive similarity based on two datasets  
miRNA_similarity_dataset1.txt and miRNA_similarity_dataset2.txt:miRNA comprehensive similarity based on two datasets  
sm_rwr_scores_dataset1.txt and sm_rwr_scores_dataset2.txt:SM topological similarity based on two datasets  
miRNA_rwr_scores_dataset1.txt and miRNA_rwr_scores_dataset2.txt:miRNA topological similarity based on two datasets  
dataset1_net1.mat,dataset1_net2.mat,dataset2_net1.mat and dataset2_net2.mat:Adjacency matrix and supplementary adjacency matrix based on two data sets  


## Environment
python == 3.6.13  
matplotlib == 3.3.2  
numpy == 1.19.2  
pandas == 1.15  
scikit-learn == 0.24.2  
scipy == 1.5.4  
tensorflow == 1.12.0  

## Train and test
Run main.py
