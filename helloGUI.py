import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
st.title("My First Streamlit GUI")
st.write("This is a simple Streamlit application to demonstrate how to create a GUI.")
st.code("print('Hello, Streamlit!')", language="python")

from numpy.random import default_rng as rng

df = pd.DataFrame(rng(0).standard_normal((20, 3)), columns=["a", "b", "c"])

st.bar_chart(df)

# bar chart
# vd1:
data = {'Gò Vấp': 4325, 'Bình Thạnh': 3105, 'Phú Nhuận': 2650}
names = list(data.keys())
values = list(data.values())
plt.bar(names, values)
plt.title("Số lượng nhà ở các quận")
plt.xlabel("Quận")
plt.ylabel("Số lượng")
st.pyplot(plt)

st.write("Bạn có hài lòng với giao diện này không")
sentiment_mapping = ["one", "two", "three", "four", "five"]
selected = st.feedback("stars")
if selected is not None:
    st.markdown(f"You selected {sentiment_mapping[selected]} star(s).")
    
# hiển thị dataframe
df = pd.read_csv("house_samples.csv")
st.dataframe(df.head())

st.table(df.head())
