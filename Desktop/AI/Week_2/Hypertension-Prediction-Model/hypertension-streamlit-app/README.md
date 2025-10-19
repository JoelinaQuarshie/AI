# Hypertension Prediction Streamlit App

This project is a Streamlit application designed to predict the risk of hypertension based on user input features. It utilizes a logistic regression model trained on a dataset containing various health metrics.

## Project Structure

```
hypertension-streamlit-app
├── src
│   ├── app.py              # Main entry point for the Streamlit application
│   ├── model.py            # Logic for loading and using the trained model
│   ├── preprocess.py       # Data preprocessing tasks
│   └── utils.py            # Utility functions used across the application
├── data
│   └── Hypertension-risk-model-main.csv  # Dataset for training and testing
├── tests
│   └── test_model.py       # Unit tests for model functions
├── requirements.txt         # Required Python packages
├── .gitignore               # Files and directories to ignore by Git
├── .github
│   └── workflows
│       └── python-app.yml   # GitHub Actions workflow configuration
├── .streamlit
│   └── config.toml         # Streamlit application configuration
├── README.md                # Project documentation
└── LICENSE                  # Licensing information
```

## Setup Instructions

1. **Clone the Repository**
   ```bash
   git clone https://github.com/yourusername/hypertension-streamlit-app.git
   cd hypertension-streamlit-app
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Requirements**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**
   ```bash
   streamlit run src/app.py
   ```

## Usage

Once the application is running, you can input various health metrics to predict the risk of hypertension. The model will provide a risk probability based on the input features.

## Testing

To run the unit tests, use the following command:
```bash
pytest tests/test_model.py
```

## License

This project is licensed under the MIT License. See the LICENSE file for more details.

## Acknowledgments

- [Streamlit](https://streamlit.io/) for the framework
- [scikit-learn](https://scikit-learn.org/) for machine learning tools
- [pandas](https://pandas.pydata.org/) for data manipulation
- [numpy](https://numpy.org/) for numerical operations

Feel free to contribute to this project by submitting issues or pull requests!