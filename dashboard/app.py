"""Start the dashboard and export its Flask server."""

import os

import dash
import dash_bootstrap_components as dbc

from dashboard.layout import build_layout

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], title="Credit Card Fraud Detection")
app.layout = build_layout()
server = app.server

# Register callbacks after creating the app.
from dashboard import callbacks  # noqa: E402,F401

if __name__ == "__main__":
    # Bind to the host port when deployed.
    port = int(os.environ.get("PORT", 8050))
    is_deployed = "PORT" in os.environ
    app.run(host="0.0.0.0", port=port, debug=not is_deployed)
