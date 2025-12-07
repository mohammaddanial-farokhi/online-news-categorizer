import pandas as pd
from bokeh.models import TabPanel, TableColumn, DataTable, Div, Spacer, ColumnDataSource, HoverTool, Slider
from bokeh.layouts import column, row
import matplotlib.pyplot as plt
from bokeh.plotting import figure
import re


def ide(data):
    # Preliminary analysis
    dtypes = [str(data[col].dtype) for col in data.columns]
    total_count = len(data)
    unique_count = [data[col].nunique() for col in data.columns]
    null_values = [data[col].isnull().sum() for col in data.columns]

    dupp_values = []
    for i in data.columns:
        variety = data[i].value_counts()
        duplicates = variety[variety > 1]
        dupp_values.append(duplicates.sum())

    source = ColumnDataSource(
        data=dict(
            column_names=list(data.columns),
            datatype=dtypes,
            count=[total_count] * len(data.columns),
            unique_val=unique_count,
            null=null_values,
            dupp=dupp_values,
        )
    )

    columns = [
        TableColumn(field="column_names", title="columns name"),
        TableColumn(field="datatype", title=" datatype"),
        TableColumn(field="count", title="count"),
        TableColumn(field="unique_val", title="unique values"),
        TableColumn(field="null", title="null values"),
        TableColumn(field="dupp", title="dupplicate values"),
    ]

    primary_table = DataTable(source=source, columns=columns, index_position=None, height=200)

    # Data Visualization

    # category2
    cat2_counts = data["Category2"].value_counts()
    labels = cat2_counts.index.tolist()
    values = cat2_counts.values.tolist()

    color = "#8EC6D6"
    colors = [color] * len(labels)

    cat2_source = ColumnDataSource(data=dict(x=labels, y=values, color=colors, label=labels))

    p1 = figure(x_range=labels, height=400, title="Category2 Distribution", toolbar_location=None, tools="hover")
    p1.vbar(x="x", top="y", width=0.9, source=cat2_source, color="color")

    hover = p1.select_one(HoverTool)
    hover.tooltips = [("Category", "@label"), ("Count", "@y")]
    hover.mode = "vline"

    p1.xgrid.grid_line_color = None
    p1.y_range.start = 0
    p1.xaxis.major_label_orientation = 1.2

    # category1
    def category1_chart(data):

        cat1_counts = data["Category"].value_counts()
        all_labels = cat1_counts.index.tolist()
        all_values = cat1_counts.values.tolist()

        def get_top_data(n):
            n = max(1, min(n, len(all_labels)))

            top_labels = all_labels[:n]
            top_values = all_values[:n]

            other_value = sum(all_values[n:]) if n < len(all_values) else 0

            top_labels = top_labels + ["Other"]
            top_values = top_values + [other_value]

            main_color = "#4a90e2"
            other_color = "#999999"
            top_colors = [main_color] * n + [other_color]

            return dict(x=top_labels, y=top_values, color=top_colors, label=top_labels)

        initial_n = 10
        source_data = get_top_data(initial_n)
        cat1_source = ColumnDataSource(data=source_data)

        p2 = figure(
            x_range=source_data["x"],
            height=400,
            title="Category1 Distribution",
            toolbar_location=None,
            tools="hover",
        )

        p2.vbar(x="x", top="y", width=0.9, source=cat1_source, color="color")

        hover = p2.select_one(HoverTool)
        hover.tooltips = [("Category", "@label"), ("Count", "@y")]
        hover.mode = "vline"

        p2.xgrid.grid_line_color = None
        p2.y_range.start = 0
        p2.xaxis.major_label_orientation = 1.2

        slider = Slider(start=10, end=20, value=initial_n, step=1, title="Top N Categories")

        def update(attr, old, new):
            n = slider.value
            new_data = get_top_data(n)
            cat1_source.data = new_data
            p2.x_range.factors = new_data["x"]

        slider.on_change("value", update)

        return row(slider, p2)

    # Date

    data["Date_clean"] = data["Date"].astype(str).str.replace('"', "").str.replace("\n", "")
    data["Date_clean"] = data["Date_clean"].apply(lambda x: re.sub(r"/+", "/", x))

    def extract_year_month(s):
        if s.startswith("138/"):
            base_year = 1380
            s = re.sub(r"^138/", "", s)
        elif s.startswith("137/"):
            base_year = 1370
            s = re.sub(r"^137/", "", s)
        else:
            return None
        parts = s.split("/")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            last_digit = int(parts[0])
            month = int(parts[1])
            year = base_year + last_digit
            if 1 <= month <= 12:
                return f"{year:04d}-{month:02d}"
        return None

    parsed_dates = data["Date_clean"].apply(extract_year_month).tolist()
    months = [int(date.split("-")[1]) for date in parsed_dates]
    months_series = pd.Series(months)

    months_counts = months_series.value_counts().sort_index()
    monthsX = months_counts.index.astype(str).tolist()
    monthsy = months_counts.values.tolist()

    colors = ["#8EC6D6"] * len(monthsX)

    months_source = ColumnDataSource(
        data=dict(
            monthsX=monthsX,
            monthsy=monthsy,
            color=colors,
        )
    )

    p3 = figure(x_range=monthsX, height=400, title="Months Distribution", toolbar_location=None, tools="hover")
    p3.vbar(x="monthsX", top="monthsy", width=0.9, source=months_source, color="color")

    hover = p3.select_one(HoverTool)
    hover.tooltips = [("Month", "@monthsX"), ("Count", "@monthsy")]  # تغییر "Category" به "Month" برای relevance
    hover.mode = "vline"

    p3.xgrid.grid_line_color = None
    p3.y_range.start = 0
    p3.xaxis.major_label_orientation = 1.2

    section1 = column(Spacer(height=20), primary_table, width=800)
    section2 = category1_chart(data)
    section3 = column(p1, width=800)
    section4 = column(p3, width=800)

    tab = column(section1, section2, section3, section4, spacing=20, width=800)
    centered_tab = row(Spacer(sizing_mode="stretch_width"), tab, Spacer(sizing_mode="stretch_width"))
    tab_panel = TabPanel(child=centered_tab, title="IDE")
    return tab_panel
