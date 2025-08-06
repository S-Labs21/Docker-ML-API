from fastapi import FastAPI
import joblib 
import numpy as np

model = joblib.load('app/model.joblib')

class_names = np.array(['setosa', 'versicolor', 'virginica'])

app = FastAPI()

@app.get('/')
def reed_root():
    return {'message' : 'Iris classification API'}

@app.post('/predict')
def predict(data: dict):
    """
    data (dict): dictionary contains features eg. {"features": [1,2,3,4]}
    """
    features = np.array(data['features']).reshape(1, -1)
    prediction = model.predict(features)
    class_name =  class_names[prediction][0]
    return {'precdicted_class' : class_name}






