"""Cost-aware concrete mix selection.

The package has four jobs, one per module:

* ``data``     - read the UCI lab data, clean it, tag each distinct mix design
* ``features`` - turn a mix into the model inputs
* ``model``    - fit and validate the strength model (grouped by mix design)
* ``cost``     - price a mix from a documented unit-price sheet
* ``optimize`` - pick the cheapest mix that meets a target strength
* ``evaluate`` - check, on mixes the model has never seen, whether those picks held
"""

__version__ = "1.0.0"
