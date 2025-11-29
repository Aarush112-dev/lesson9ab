import pandas as pd
import numpy as np

data = pd.read_csv("Lesson 9 - Recommendation Systems\movies_metadata.csv")
data.info()

#v = data["vote_count"]
m = data["vote_count"].quantile(0.90) #top 10% of votes
#r = data["vote_average"]
c = data["vote_average"].mean()

def calculate_wt_rating(x,m=m,c=c):
    v = x["vote_count"]
    r = x["vote_average"]
    return (v/v+m)*r + (m/v+m)*c

data_copy = data.copy().loc[data["vote_count"]>=m] #filters out all movies that have a qualified rating
data_copy["score"] = data_copy.apply(calculate_wt_rating,axis=1)
data_copy.info()

data_copy = data_copy.sort_values("score",ascending=False)
print(data_copy[["title","vote_count","score","vote_average"]].head(10))



"""
Weighted Rating - 

(v/v+m)*R + (m/v+m)*C

v is the number of votes (vote_count)
m is the minimum votes required to be listed in chart
R is the average rating for the movie (vote_average)
C is the mean vote across the whole report
"""