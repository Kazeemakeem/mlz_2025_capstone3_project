import pickle

import pandas as pd
import numpy as np
import sklearn


from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier


print(f'pandas=={pd.__version__}')
print(f'numpy=={np.__version__}')
print(f'sklearn=={sklearn.__version__}')

def load_data():

    df = pd.read_csv('breast-cancer.csv')

    df.columns = df.columns.str.lower().str.replace(' ', '_')
    df.columns = df.columns.str.lower().str.replace('-', '_')
    
    df['diagnosis'] = df['diagnosis'].str.strip()
    df['diagnosis'] = (df['diagnosis'] == "M").astype(int)

    return df

def train_model(df):
	features = df.columns.tolist()
	features.remove('diagnosis') 
			
	y_train = df.diagnosis

	X = df[features]
	X_mean = np.mean(X, axis=0)
	X_std = np.std(X, axis=0)
	X_scaled = (X - X_mean) / X_std
	cov_matrix = np.cov(X_scaled.T)

	eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
	idx = eigenvalues.argsort()[::-1]
	eigenvalues = eigenvalues[idx]
	eigenvectors = eigenvectors[:, idx]

	total_variance = np.sum(eigenvalues)
	var_exp = eigenvalues / total_variance
	cum_var_exp = np.cumsum(var_exp)

	k = np.argmax(cum_var_exp >= 0.95) + 1
	projection_matrix = eigenvectors[:, :k]

	X_pca = np.dot(X_scaled, projection_matrix)
	pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(k)])

	df = pca_df

	features = df.columns.tolist()
	
	train_dict = df[features].to_dict(orient='records')

	dv = DictVectorizer(sparse=False)
	X_train = dv.fit_transform(train_dict)


	rf = RandomForestClassifier(n_estimators=100,
			max_depth=20,
			min_samples_leaf=3,
			random_state=1)
	
	model = rf.fit(X_train, y_train)

	return dv, model


def save_model(dv, model, output_file):
    with open(output_file, 'wb') as f_out:
        pickle.dump({'vectorizer': dv, 'model': model}, f_out)



df = load_data()
dv, model = train_model(df)
save_model(dv, model, 'model.bin')

print('Model saved to model.bin')