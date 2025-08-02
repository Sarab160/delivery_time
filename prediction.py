import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
df=pd.read_csv("delivery.csv")

# plt.scatter(df["distance_km"],df["delivery_time"])
# plt.show()

# print(df.isnull().sum())
# print(df.duplicated())
print(df.columns)

X=df[["distance_km","rider_speed"]]
Y=df["delivery_time"]
feature_encode=df[["weather"]]
ohe =OneHotEncoder(sparse_output=False,drop="first")
encode_array=ohe.fit_transform(feature_encode)
get_columns=ohe.get_feature_names_out(["weather"])
encode_df=pd.DataFrame(encode_array,columns=get_columns)

X_final=pd.concat([X,encode_df],axis=1)
print(X_final)

x_train,x_test,y_train,y_test=train_test_split(X_final,Y,test_size=0.2,random_state=42)
le=LinearRegression()
le.fit(x_train,y_train)

ac=le.score(x_test,y_test)
print(ac)