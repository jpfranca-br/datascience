# Data Science for Digital Transformation Study

This study was conducted as part of the *Data Science for Digital Transformation* course within the **[Master in Digital Transformation (MDT)](https://ecoawordpress.usuarios.rdc.puc-rio.br/mdt/)** program at PUC-Rio, taught by Professor Dr. Dan Reznik. It aimed to explore data integration, profiling, and predictive modeling using socio-economic and transport data from Rio de Janeiro, Brazil.

**Note:** This repository served solely as a learning exercise and was not submitted as an official project to the professor.

## TL;DR

- **What it is:** a learning exercise from PUC-Rio's Data Science course. It cleans and analyzes Rio de Janeiro subway ridership, population and GDP data, and tries to forecast them with a neural network.
- **Install:** Python 3.11, then `pip install pandas matplotlib scikit-learn seaborn tensorflow`
- **Run:** `python main.py`. Adjust plots, prediction and saving in `config.py`.
- **Output:** charts and predictions in `images/` (when `SAVE` is on in `config.py`).

---

## Study Overview

The study integrates and analyzes data on subway ridership, population, and GDP in Rio de Janeiro. Its purpose is to derive insights into socio-economic patterns and explore predictive modeling using neural networks.

### Data Sources

The following data sources were utilized:

1. **Subway Ridership Data (1998-2023)**  
   Available on Kaggle: [link](https://www.kaggle.com/datasets/lxncylot/brazil-rio-de-janeiro-subway-1998-2023).

2. **GDP Data for Rio de Janeiro (1999-2021)**  
   Sourced from IBGE: [link](https://cidades.ibge.gov.br/brasil/rj/rio-de-janeiro/pesquisa/38/47001?indicador=46997&ano=2021).

3. **Population Data for Rio de Janeiro (1970, 1980, 1990-2024)**  
   Available on Data Rio: [link](https://www.data.rio/documents/90106eb8874f4e8fbbc27678bbb1e772/about).

---

## Features

### 1. **Data Cleaning**
   - Preprocessing subway ridership data, addressing missing values and formatting inconsistencies.
   - Interpolating gaps in population data.
   - Consolidating GDP data into a single, unified time series.

### 2. **Data Profiling and Analysis**
   - Generating descriptive profiles with statistics and unique value analysis.
   - Visualizing missing data distributions.
   - Performing exploratory analysis using scatter plots, line charts, box plots, and heatmaps.

### 3. **Predictive Modeling**
   - Implementing a neural network model to forecast trends in ridership, population, and GDP.
   - Normalizing data using min-max scaling.
   - Comparing predicted and actual values through visualizations.

---

## Installation

To replicate this study, ensure Python 3.11 and the following libraries are installed:

```bash
pip install pandas matplotlib scikit-learn seaborn tensorflow
```

---

## Usage

### Configuration:
Adjust settings in `config.py` for plotting, prediction, and debugging. Key parameters include:
- `split_year` for training/testing division.
- `epochs` and `batch_size` for training configurations.

### Execution:
Run `main.py` to:
1. Profile and clean subway, population, and GDP datasets.
2. Perform exploratory data analysis.
3. Train and evaluate the neural network model (if `PREDICTION` is enabled in `config.py`).

### Output:
Results, including visualizations and prediction data, are saved in the `images` directory (if `SAVE` is enabled in `config.py`).

---

## File Structure

- **`main.py`**: Core script for data loading, analysis, and prediction.
- **`config.py`**: Adjustable parameters for the study.
- **`user_data_lib.py`**: Functions for data profiling and predictive modeling.
- **`user_graph_lib.py`**: Visualization tools.
- **`user_text_lib.py`**: Debugging and textual output utilities.

---

## Example Visualization

Below is an example of a correlation matrix visualization from this study:

![Correlation Matrix](https://github.com/jpfranca-br/datascience/blob/main/images/Matriz%20de%20Correla%C3%A7%C3%A3o%20-%20Passageiros,%20PIB%20e%20Popula%C3%A7%C3%A3o%20-%20Todos%20os%20Anos.png?raw=true)
