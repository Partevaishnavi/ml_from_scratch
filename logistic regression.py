import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from mlxtend.plotting import plot_decision_regions
x,y= make_classification(n_features=2,n_redundant=0,n_informative=2,random_state=42)
model= LogisticRegression().fit(x,y)
plot_decision_regions(x,y,clf=model)
plt.show()