import pandas as pd
import numpy as np

#part a
df=pd.read_csv("p2_usage.csv")

#part-b
chat=df["Chat"].to_numpy()#using to numpy
videos=np.array(df["Video"])
study=np.array(df["Study"])
games=np.array(df["Games"])
print(np.size(chat))

#part-c
print(chat.sum())
print(videos.sum())
print(study.sum())
print(games.sum())
print((chat.mean()).round(1))
print((videos.mean()).round(1))
print((study.mean()).round(1))
print((games.mean()).round(1))

#part-d
effective=np.array(study-games)
print(effective)
bestd=effective.argmax();
print(bestd+1)
worstd=effective.argmin();
print(worstd+1)

