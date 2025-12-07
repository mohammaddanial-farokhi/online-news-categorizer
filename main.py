import numpy as np
import pandas as pd

from ide import ide
from bokeh.io import curdoc
from bokeh.models import Tabs
from modeling import modeling


data = pd.read_csv("per.csv")
ide_table = ide(data)
modeling_finall=modeling(data)


finall = Tabs(tabs=[ide_table,modeling_finall])
curdoc().add_root(finall)

