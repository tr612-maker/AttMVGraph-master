import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import random
import tensorflow as tf




def normalize_features(feat):

    degree = np.asarray(feat.sum(1)).flatten()

    # set zeros to inf to avoid dividing by zero
    degree[degree == 0.] = np.inf
    degree_inv = 1. / degree
    degree_inv_mat = sp.diags([degree_inv], [0])
    feat_norm = degree_inv_mat.dot(feat)

    return feat_norm

def sample_mask(idx, l):
    mask = np.zeros(l)
    mask[idx] = 1
    return np.array(mask, dtype=np.bool)
# If you change to dataset 2, please modify accordingly
def load_label():
    print('loading labels...')
    labels = np.loadtxt("data\\dataset1\\SM-miRNA数字关联1.txt")

    temp_label = np.zeros((831, 541))
    for temp in labels:
        temp_label[int(temp[0]) - 1, int(temp[1]) - 1] = int(temp[2])
    labels = temp_label

# Select Network
def load_data(graph_type,args):

    print('loading adj...')

    P = {}
    P_v ={}
    num_sm = 831
    num_mi = 541
    interaction = np.zeros((num_sm + num_mi, num_sm + num_mi))

    if graph_type == "dataset1_net1":
        P = sio.loadmat('data\\dataset1_net1.mat')
        P_v = P['interaction']

        interaction = np.vstack((
            np.hstack((np.zeros((num_sm, num_sm)), P_v)),
            np.hstack((P_v.T, np.zeros((num_mi, num_mi))))
        ))
        interaction = preprocess_adj(interaction)

    elif graph_type == "dataset1_net2":
        P = sio.loadmat('data\\dataset1_net2.mat')
        P_v = P['dataset1_net2']

        interaction = np.vstack((
            np.hstack((np.zeros((num_sm, num_sm)), P_v)),
            np.hstack((P_v.T, np.zeros((num_mi, num_mi))))
        ))


        interaction = preprocess_adj(P)

    interaction = sp.csr_matrix(interaction)


    attributes_list = []
    print('loading attributes...')
    sm_feat_list = []
    mi_feat_list = []

    for attribute in args.attributes:
        if attribute =='features':
            F1_feat = np.loadtxt("data\\dataset1\\sm_rwr_scores_dataset1.txt")
            F2_feat = np.loadtxt("dataset1\miRNA_rwr_scores_dataset1.txt")

            sm_feat_list.append(F1_feat)
            mi_feat_list.append(F2_feat)


        elif attribute =='similarity':
            F1_sim = np.loadtxt("data\\dataset1\\Sm_similarity_dataset1.txt")
            F2_sim = np.loadtxt("data\\dataset1\\miRNA_similarity_dataset1.txt")

            sm_feat_list.append(F1_sim)
            mi_feat_list.append(F2_sim)

    fused_sm = fuse_single_type(sm_feat_list)  # shape: [831, d]
    fused_mi = fuse_single_type(mi_feat_list)  # shape: [541, d]


    features = np.vstack((
        np.hstack((fused_sm, np.zeros((fused_sm.shape[0], fused_mi.shape[1])))),
        np.hstack((np.zeros((fused_mi.shape[0], fused_sm.shape[1])), fused_mi))
    ))  # shape: [1372, 1372]
    features = normalize_features(features)
    features = sp.csr_matrix(features)
    num_sm = F1_feat.shape[0]
    num_mi =F2_feat.shape[0]

    # Get data in the adjacency matrix
    print('loading labels...')
    labels = np.loadtxt("data\\dataset1\\SM-miRNA数字关联1.txt")

    temp_label = np.zeros((num_sm, num_mi), dtype=int)
    for temp in labels:
        temp_label[int(temp[0])-1, int(temp[1])-1] = int(temp[2])
    labels = temp_label
    print("正样本数：", np.sum(labels))
    return interaction, features, labels, num_sm, num_mi , P






def generate_mask(labels,N):  
    num = 0
    A = sp.csr_matrix((labels[:,2],(labels[:,0]-1, labels[:,1]-1)),shape=(831,541)).toarray()
    mask = np.zeros(A.shape)
    label_neg=np.zeros((1*N,2)) 
    while(num<1*N):
        a = random.randint(0,830)
        b = random.randint(0,540)
        if A[a,b] != 1 and mask[a,b] != 1:
            mask[a,b] = 1
            label_neg[num,0]=a
            label_neg[num,1]=b
            num += 1
    mask = np.reshape(mask,[-1,1])  
    return mask,label_neg


def test_negative_sample(labels,N,negative_mask):
    num = 0
    random.seed(42)
    A = sp.csr_matrix((labels[:,2],(labels[:,0]-1, labels[:,1]-1)),shape=(831,541)).toarray()
    mask = np.zeros(A.shape)
    test_neg=np.zeros((1*N,2))  
    while(num<1*N):
        a = random.randint(0,830)
        b = random.randint(0,540)
        if A[a,b] != 1 and mask[a,b] != 1:
            mask[a,b] = 1
            test_neg[num,0]=a
            test_neg[num,1]=b
            num += 1
    return test_neg



def div_list(ls,n):
    ls_len=len(ls)  
    j = ls_len//n
    ls_return = []  
    for i in range(0,(n-1)*j,j):  
        ls_return.append(ls[i:i+j])  
    ls_return.append(ls[(n-1)*j:])  
    return ls_return


def glorot(shape, name=None):
    tf.random.set_seed(42)
    init_range = np.sqrt(6.0/(shape[0] +shape[1]))
    initial = tf.random.uniform(shape, minval=-init_range, maxval=init_range, dtype=tf.float32)
    return tf.Variable(initial, name=name)


def normalize_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
    return adj.toarray()


def preprocess_adj(adj):

    adj_normalized = adj +np.eye(adj.shape[0])

    return adj_normalized

# Channel Attention Fusion
def fuse_single_type(F_list, enhance=True):

    enhanced_list = []
    for i, F in enumerate(F_list):
        if enhance:
            if i % 2 == 0:
                F_ = np.tanh(F)
            else:
                F_ = np.square(F)
            F_ += np.random.normal(0, 0.001, size=F.shape)
        else:
            F_ = F
        enhanced_list.append(F_)

    stacked = np.stack(enhanced_list, axis=-1)
    C = stacked.shape[-1]

    with tf.Graph().as_default():
        x = tf.convert_to_tensor(stacked, dtype=tf.float32)
        x = tf.expand_dims(x, axis=0)

        gap = tf.reduce_mean(x, axis=[1, 2])
        raw_weights = tf.keras.layers.Dense(C)(gap)
        weights = tf.nn.softmax(raw_weights)
        weights = tf.reshape(weights, [1, 1, 1, C])

        x_weighted = x * weights
        fused = tf.reduce_sum(x_weighted, axis=-1)


        fused = tf.squeeze(fused, axis=0)
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            fused_np, weights_np = sess.run([fused, weights])

        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            fused_np = sess.run(fused)
    return fused_np
