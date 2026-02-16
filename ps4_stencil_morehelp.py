# If you consider packages or modules other than the following imported
# as absolutely necessary, then please contact the teaching team.
# Note also that `pandas` is allowed, but only when using it together with
# `matplotlib` or `plotnine`.

import csv
import math
import numpy as np
import collections
import pprint
import pandas as pd
import matplotlib
import plotnine as p9

"""
INAFU6503: Applying Machine Learning
Problem Set 4: Prediction
Professor Daniel Bjorkegren
Columbia University


Fill in the functions `load_data`, `partition_loss`, `build_tree`, and
`predict` and complete parts where it says "TODO" as needed to complete the
tasks in the problem set documnetation.

This is a version of the code that has much more stencil
code for you to work with. If you feel that this is not too challenging,
please take a look at "ps4_stencil.py" and work with the said file.
"""


# ------------------- READING IN DATA ------------------------------------

"""************************************************************************
* function:  load_data(for_prediction)
* arguments:
*       -for_prediction: boolean that is "True" if reading in unlabeled data for
*                        making predictions (i.e., 'loans_B_unlabeled.csv'),
*                        "False" if reading in labeled data to build a
*                        regression tree (i.e., 'loans_A_labeled.csv')
* return value:  a list of tuples representing the labeled loans data if
*                `for_prediction` is False; a list of dictionaries to represent
*                features of unlabeled loans data if `for_prediction` is True
*
* TODO:  Read in the loans data from the provided csv file. If `for_prediction`
*        is False, store the observations as a list of tuples (a, b), where 'a'
*        is a dictionary of features and 'b' is the value of the
*        `days_until_funded` variable. If `for_prediction` is True, store the
*        observations as a list of dictionaries where each dictionary is that
*        of features.
************************************************************************"""


def load_data(for_prediction=False):
    file = "tables/loans_A_labeled.csv"
    if for_prediction:
        file = "tables/loans_B_unlabeled.csv"
    data = []

    with open(file, "rt", encoding="utf8") as f:
        dict_reader = csv.DictReader(f)

        for row in dict_reader:
            features = {}

            # Preserve the loan ID for prediction output
            features["ID"] = row["id"]

            # ---- Gender feature (binary) ----
            features["is_female"] = 1 if row.get("gender", "") == "F" else 0

            # ---- Pictured feature (binary) ----
            features["pictured"] = int(row.get("pictured", 0))

            # ---- Loan amount bins (fixed thresholds) ----
            loan_amount = float(row.get("loan_amount", 0))
            features["loan_amount"] = loan_amount
            features["loan_amount_low"] = 1 if loan_amount <= 250 else 0
            features["loan_amount_medlow"] = 1 if 250 < loan_amount <= 500 else 0
            features["loan_amount_medhigh"] = 1 if 500 < loan_amount <= 1000 else 0
            features["loan_amount_high"] = 1 if loan_amount > 1000 else 0

            # ---- Repayment term bins (fixed thresholds) ----
            term = float(row.get("repayment_term", 12))
            features["repayment_term"] = term
            features["term_short"] = 1 if term <= 8 else 0
            features["term_medium"] = 1 if 8 < term <= 14 else 0
            features["term_long"] = 1 if 14 < term <= 24 else 0
            features["term_very_long"] = 1 if term > 24 else 0

            # ---- Sector indicators (binary) ----
            sector = row.get("sector", "")
            for s in ["Agriculture", "Food", "Retail", "Services", "Clothing",
                       "Education", "Housing", "Arts", "Health",
                       "Transportation", "Manufacturing", "Construction",
                       "Personal Use"]:
                features[f"sector_{s}"] = 1 if sector == s else 0

            # ---- Country indicators (top countries, binary) ----
            country = row.get("country", "")
            for c in ["Philippines", "Kenya", "El Salvador", "Cambodia",
                       "Peru", "Pakistan", "Paraguay", "Tajikistan",
                       "Bolivia", "Uganda", "Guatemala", "Nicaragua",
                       "Togo", "Senegal", "Ghana", "India", "Vietnam",
                       "Indonesia", "Ecuador", "Colombia"]:
                features[f"country_{c}"] = 1 if country == c else 0

            # ---- Description keyword features (binary) ----
            description = row.get("description", "").lower()
            for keyword in ["business", "farm", "school", "family",
                            "children", "food", "water", "house",
                            "health", "livestock", "community",
                            "education", "market", "crop", "expand",
                            "small", "rural", "support", "improve",
                            "purchase"]:
                features[f"desc_{keyword}"] = 1 if keyword in description else 0

            # ---- Description length feature (binned) ----
            desc_len = len(description)
            features["desc_short"] = 1 if desc_len < 200 else 0
            features["desc_medium"] = 1 if 200 <= desc_len < 400 else 0
            features["desc_long"] = 1 if desc_len >= 400 else 0

            # ---- Number of languages feature ----
            languages = row.get("languages", "")
            num_langs = len([l for l in languages.split("|") if l.strip()])
            features["multilingual"] = 1 if num_langs > 1 else 0

            # ---- Posted date features ----
            posted_date = row.get("posted_date", "2014-01-01")
            try:
                parts = posted_date.split("-")
                month = int(parts[1])
                features["posted_q1"] = 1 if month <= 3 else 0
                features["posted_q2"] = 1 if 4 <= month <= 6 else 0
                features["posted_q3"] = 1 if 7 <= month <= 9 else 0
                features["posted_q4"] = 1 if month >= 10 else 0
            except (IndexError, ValueError):
                features["posted_q1"] = 0
                features["posted_q2"] = 0
                features["posted_q3"] = 0
                features["posted_q4"] = 0

            # Append to data list
            if not for_prediction:
                days = float(row["days_until_funded"])
                data.append((features, days))
            else:
                data.append(features)

    return data


# ------------------- CREATING ADDITIONAL FEATURES ---------------------------

"""
* TODO: Create features to be used in your regression tree.
*
* As an example for dealing with continuous variables, function
* `continuous_to_percentile` is provided below. This function is by no means
* an exhaustive method to deal with continuous or other types of variables in
* the dataset.
"""

"""************************************************************************
* function:  continuous_to_percentile(observations, continuous_var, n_bins)
* arguments:
*       -observations: a list of tuples (a, b) representing loans data, where
*                      'a' is a dictionary of features and 'b' is the value of
*                      the `days_until_funded` variable
*       -continuous_var: string representing the feature whose values are
*                        considered continuous rather than binary or
*                        categorical
*       -n_bins: integer to indicate how many "bins" of percentiles should be
*                created for the continuous variable. For instance, if it is
*                4, the function will create quartiles (i.e., 0-25th, 25-50th,
*                50-75th, and 75-100th percentiles) and create a binary
*                variable each for a quartile that equals to 1 if it falls
*                within the said quartile.
*
* example use case:
*     # assuming `load_data` function was written correctly
*     data = load_data()
*
*     # example with the variable "loan_amount"
*     modified_data = continuous_to_percentile(data, "loan_amount", 4)
*
* return value:  a list of tuples representing the loans data, but with the
*                specified 'continuous_var' replaced by binary variables
*                as written in the description for 'n_bins'.
************************************************************************"""


def continuous_to_percentile(observations, continuous_var, n_bins=4):
    var_values = [float(obs[0][continuous_var]) for obs in observations]
    percentiles_to_calc = [(i + 1) * 100 / n_bins for i in range(0, n_bins)]
    percentiles = np.percentile(var_values, percentiles_to_calc)
    new_var_names = [f"{continuous_var}_{i}_{n_bins}" for i in range(1, n_bins + 1)]

    new_data = []
    for obs in observations:
        features, days_until_funded = obs

        # copying, otherwise the original dataset will be modified
        features_to_modify = features.copy()
        var_value = float(features_to_modify.pop(continuous_var))

        for var in new_var_names:
            features_to_modify[var] = 0

        for i, percentile in enumerate(percentiles):
            var_name = new_var_names[i]
            if i == 0:
                if var_value <= percentile:
                    features_to_modify[var_name] = 1
            else:
                lower_bound = percentiles[i - 1]
                if (var_value > lower_bound) and (var_value <= percentile):
                    features_to_modify[var_name] = 1

        new_data.append((features_to_modify, days_until_funded))

    return new_data


# -------------------- BUILDING BLOCKS FOR TREES -------------------------

"""************************************************************************
* function: partition_loss(subsets)
* arguments:
* 		-subsets:  a list of lists of labeled data (representing groups
				   of observations formed by a split)
* return value:  loss value of a partition into the given subsets
*
* TODO: Write a function that computes the loss of a partition for
*       given subsets
************************************************************************"""


def partition_loss(subsets):
    total_count = sum(len(subset) for subset in subsets)
    if total_count == 0:
        return float('inf')

    weighted_mse = 0.0
    for subset in subsets:
        n = len(subset)
        if n == 0:
            continue
        values = [obs[1] for obs in subset]
        mean_val = sum(values) / n
        mse = sum((v - mean_val) ** 2 for v in values) / n
        weighted_mse += (n / total_count) * mse

    return weighted_mse


"""************************************************************************
* function: partition_by(inputs, attribute)
* arguments:
* 		-inputs:  a list of observations in the form of tuples
*		-attribute:  an attribute on which to split
* return value:  a list of lists, where each list represents a subset of
*				 the inputs that share a common value of the given
*				 attribute
************************************************************************"""


def partition_by(inputs, attribute):
    groups = collections.defaultdict(list)
    for input_ in inputs:
        key = input_[0][attribute]  # gets the value of the specified attribute
        groups[key].append(input_)  # add the input to the appropriate group
    return groups


"""************************************************************************
* function: partition_loss_by(inputs, attribute)
* arguments:
* 		-inputs:  a list of observations in the form of tuples
*		-attribute:  an attribute on which to split
* return value:  the loss value of splitting the inputs based on the
*				 given attribute
************************************************************************"""


def partition_loss_by(inputs, attribute):
    partitions = partition_by(inputs, attribute)
    return partition_loss(partitions.values())


# -------------------- BUILDING A REGRESSION TREE -------------------------


"""************************************************************************
* function:  build_tree(inputs, num_levels, split_candidates=None)
*
* arguments:
* 		-inputs:  labeled data used to construct the tree; should be in the
*				  form of a list of tuples (a, b) where 'a' is a dictionary
*				  of features and 'b' is a label
*		-num_levels:  the goal number of levels for our output tree
*		-split_candidates:  variables that we could possibly split on.  For
*							our first level, all variables are candidates
*							(see first two lines in the function).
*
* return value:  a tree in the form of a tuple (a, b) where 'a' is the
*				 variable to split on and 'b' is a dictionary representing
*				 the outcome class/outcome for each value of 'a'.
*
* TODO:  Write a recursive function that builds a REGRESSION tree (NOT a
*        classification tree!) of the specified number of levels based on
*        labeled data "inputs"
************************************************************************"""


def build_tree(inputs, num_levels, split_candidates=None):
    # if first pass, all keys are split candidates
    if split_candidates is None:
        split_candidates = inputs[0][0].keys()
    split_candidates = list(split_candidates)

    # Compute the mean prediction for this node (used as leaf value)
    values = [obs[1] for obs in inputs]
    mean_prediction = sum(values) / len(values)

    # Leaf node conditions: return the average days_until_funded
    if num_levels == 0 or len(split_candidates) == 0:
        return mean_prediction

    # If all labels are the same, no need to split further
    if len(set(values)) == 1:
        return mean_prediction

    # Find the best attribute to split on by computing loss for each candidate
    losses = []
    for attribute in split_candidates:
        loss = partition_loss_by(inputs, attribute)
        losses.append((loss, attribute))

    # Select the best attribute (minimum loss)
    best_loss, best_attr = min(losses, key=lambda x: x[0])

    # If the best split doesn't improve on no split, return a leaf
    current_loss = partition_loss([inputs])
    if best_loss >= current_loss:
        return mean_prediction

    # Create a partition using partition_by and the best attribute
    inputs_partitioned = partition_by(inputs, best_attr)

    # Update split candidates by removing the best attribute
    new_split_candidates = [c for c in split_candidates if c != best_attr]

    # Recursively build subtrees for each partition value
    subtree_dict = dict()
    for attr_value, subset in inputs_partitioned.items():
        if len(subset) == 0:
            subtree_dict[attr_value] = mean_prediction
        else:
            subtree_dict[attr_value] = build_tree(
                subset, num_levels - 1, new_split_candidates
            )

    # Store a default prediction for unseen attribute values
    subtree_dict["_default"] = mean_prediction

    return (best_attr, subtree_dict)


# -------------------- PREDICTION WITH A REGRESSION TREE ------------------

"""************************************************************************
* function:  predict(tree, to_predict)
*
* arguments:
* 		-tree:  a tree built with the build_tree function
*		-to_predict:  a dictionary of features
*
* return value:  a value indicating a prediction of days_until_funded

* TODO:  Write a recursive function that uses "tree" and the values in the
*		 dictionary "to_predict" to output a predicted value.
************************************************************************"""


def predict(tree, to_predict):
    # Base case: if the tree is a leaf (a number), return it
    if not isinstance(tree, tuple):
        return tree

    # Internal node: unpack the attribute and subtree dictionary
    attribute, subtree_dict = tree

    # Get the observation's value for this attribute
    attr_value = to_predict.get(attribute)

    # Look up the appropriate subtree
    if attr_value in subtree_dict:
        subtree = subtree_dict[attr_value]
    elif "_default" in subtree_dict:
        subtree = subtree_dict["_default"]
    else:
        # Fallback: average all numeric leaf values in the subtree
        numeric_vals = [v for v in subtree_dict.values()
                        if isinstance(v, (int, float))]
        if numeric_vals:
            return sum(numeric_vals) / len(numeric_vals)
        return 0

    return predict(subtree, to_predict)


# ------------------- HELPER: COMPUTE MSE ---------------------------------

def compute_mse(tree, data):
    """Compute mean squared error of tree predictions on labeled data."""
    errors = []
    for features, actual in data:
        predicted = predict(tree, features)
        errors.append((predicted - actual) ** 2)
    return sum(errors) / len(errors)


# ------------------- CREATE LOANS_AB_PREDICTED.CSV FILE ------------------

"""************************************************************************

* TODO:  Based on the loans_AB_unlabeled.csv file,
*	 write a loop using the predict function and create a new csv file.
*        The resulting file must have two columns:
*                - "ID"
*                - "days_until_funded_[Group Initials Here]"
*        The resulting file must be named:
*                - loans_AB_predicted_[Group Initials Here].csv
*        Keep the same IDs present in the loans_AB_unlabeled.csv dataset.

************************************************************************"""

if __name__ == "__main__":
    # ---- Load labeled training data ----
    print("Loading labeled training data...")
    data = load_data(for_prediction=False)
    print(f"Loaded {len(data)} labeled observations")

    # Determine all feature keys (excluding ID)
    all_features = [k for k in data[0][0].keys() if k != "ID"]
    print(f"Total features available: {len(all_features)}")

    # ---- Define feature groups for different models ----
    country_features = [f for f in all_features if f.startswith("country_")]
    sector_features = [f for f in all_features if f.startswith("sector_")]
    desc_features = [f for f in all_features if f.startswith("desc_")]
    loan_bin_features = ["loan_amount_low", "loan_amount_medlow",
                         "loan_amount_medhigh", "loan_amount_high"]
    term_bin_features = ["term_short", "term_medium", "term_long",
                         "term_very_long"]
    borrower_features = ["is_female", "pictured"]
    date_features = ["posted_q1", "posted_q2", "posted_q3", "posted_q4"]
    misc_features = ["multilingual", "desc_short", "desc_medium", "desc_long"]

    # ---- Define 5+ model configurations ----
    models = [
        {
            "name": "Model 1: Country + Sector (depth 3)",
            "description": "Uses only country and sector binary indicators "
                           "with a shallow tree of depth 3. Tests whether "
                           "geographic and sector information alone can predict "
                           "funding time.",
            "depth": 3,
            "features": country_features + sector_features
        },
        {
            "name": "Model 2: All binary features (depth 3)",
            "description": "Uses all engineered binary features (country, sector, "
                           "loan amount bins, term bins, borrower info, description "
                           "keywords, date, and language) with depth 3. Tests a "
                           "broad feature set with a shallow tree.",
            "depth": 3,
            "features": (country_features + sector_features + loan_bin_features +
                         term_bin_features + borrower_features + desc_features +
                         date_features + misc_features)
        },
        {
            "name": "Model 3: All binary features (depth 5)",
            "description": "Same broad feature set as Model 2 but with a deeper "
                           "tree of depth 5 to capture more complex interactions. "
                           "Tests whether additional depth improves predictions.",
            "depth": 5,
            "features": (country_features + sector_features + loan_bin_features +
                         term_bin_features + borrower_features + desc_features +
                         date_features + misc_features)
        },
        {
            "name": "Model 4: Loan + Term + Borrower (depth 4)",
            "description": "Uses only loan characteristics (amount bins, repayment "
                           "term bins) and borrower info (gender, pictured). Tests "
                           "whether numeric loan characteristics are more predictive "
                           "than categorical features.",
            "depth": 4,
            "features": loan_bin_features + term_bin_features + borrower_features
        },
        {
            "name": "Model 5: Description keywords + Country (depth 4)",
            "description": "Uses description keyword indicators and country indicators "
                           "with depth 4. Tests whether text-based features combined "
                           "with geography provide good predictions.",
            "depth": 4,
            "features": desc_features + country_features
        },
        {
            "name": "Model 6: All features (depth 4)",
            "description": "Uses all binary features with a moderate depth of 4. "
                           "Balances between the shallow Model 2 and deep Model 3 "
                           "to find a good bias-variance tradeoff.",
            "depth": 4,
            "features": (country_features + sector_features + loan_bin_features +
                         term_bin_features + borrower_features + desc_features +
                         date_features + misc_features)
        },
    ]

    # ---- Build and evaluate each model ----
    print("\n" + "=" * 70)
    print("MODEL EVALUATION RESULTS")
    print("=" * 70)

    best_model = None
    best_mse = float('inf')
    best_tree = None
    best_features = None

    for i, model_config in enumerate(models):
        print(f"\nBuilding {model_config['name']}...")
        tree = build_tree(data, model_config["depth"], model_config["features"])
        mse = compute_mse(tree, data)

        print(f"  MSE: {mse:.4f}")
        print(f"  Features used: {len(model_config['features'])}")
        print(f"  {model_config['description']}")

        if mse < best_mse:
            best_mse = mse
            best_model = model_config["name"]
            best_tree = tree
            best_features = model_config["features"]

    print("\n" + "=" * 70)
    print(f"BEST MODEL: {best_model}")
    print(f"BEST MSE: {best_mse:.4f}")
    print("=" * 70)

    # ---- Generate predictions on unlabeled data ----
    print("\nLoading unlabeled data for prediction...")

    # Read the unlabeled file using the same feature engineering
    prediction_data = []
    with open("tables/loans_AB_unlabeled.csv", "rt", encoding="utf8") as f:
        dict_reader = csv.DictReader(f)
        for row in dict_reader:
            features = {}
            features["ID"] = row["id"]
            features["is_female"] = 1 if row.get("gender", "") == "F" else 0
            features["pictured"] = int(row.get("pictured", 0))

            loan_amount = float(row.get("loan_amount", 0))
            features["loan_amount"] = loan_amount
            features["loan_amount_low"] = 1 if loan_amount <= 250 else 0
            features["loan_amount_medlow"] = 1 if 250 < loan_amount <= 500 else 0
            features["loan_amount_medhigh"] = 1 if 500 < loan_amount <= 1000 else 0
            features["loan_amount_high"] = 1 if loan_amount > 1000 else 0

            term = float(row.get("repayment_term", 12))
            features["repayment_term"] = term
            features["term_short"] = 1 if term <= 8 else 0
            features["term_medium"] = 1 if 8 < term <= 14 else 0
            features["term_long"] = 1 if 14 < term <= 24 else 0
            features["term_very_long"] = 1 if term > 24 else 0

            sector = row.get("sector", "")
            for s in ["Agriculture", "Food", "Retail", "Services", "Clothing",
                       "Education", "Housing", "Arts", "Health",
                       "Transportation", "Manufacturing", "Construction",
                       "Personal Use"]:
                features[f"sector_{s}"] = 1 if sector == s else 0

            country = row.get("country", "")
            for c in ["Philippines", "Kenya", "El Salvador", "Cambodia",
                       "Peru", "Pakistan", "Paraguay", "Tajikistan",
                       "Bolivia", "Uganda", "Guatemala", "Nicaragua",
                       "Togo", "Senegal", "Ghana", "India", "Vietnam",
                       "Indonesia", "Ecuador", "Colombia"]:
                features[f"country_{c}"] = 1 if country == c else 0

            description = row.get("description", "").lower()
            for keyword in ["business", "farm", "school", "family",
                            "children", "food", "water", "house",
                            "health", "livestock", "community",
                            "education", "market", "crop", "expand",
                            "small", "rural", "support", "improve",
                            "purchase"]:
                features[f"desc_{keyword}"] = 1 if keyword in description else 0

            desc_len = len(description)
            features["desc_short"] = 1 if desc_len < 200 else 0
            features["desc_medium"] = 1 if 200 <= desc_len < 400 else 0
            features["desc_long"] = 1 if desc_len >= 400 else 0

            languages = row.get("languages", "")
            num_langs = len([l for l in languages.split("|") if l.strip()])
            features["multilingual"] = 1 if num_langs > 1 else 0

            posted_date = row.get("posted_date", "2014-01-01")
            try:
                parts = posted_date.split("-")
                month = int(parts[1])
                features["posted_q1"] = 1 if month <= 3 else 0
                features["posted_q2"] = 1 if 4 <= month <= 6 else 0
                features["posted_q3"] = 1 if 7 <= month <= 9 else 0
                features["posted_q4"] = 1 if month >= 10 else 0
            except (IndexError, ValueError):
                features["posted_q1"] = 0
                features["posted_q2"] = 0
                features["posted_q3"] = 0
                features["posted_q4"] = 0

            prediction_data.append(features)

    print(f"Loaded {len(prediction_data)} observations for prediction")

    # ---- Write predictions to CSV ----
    output_file = "tables/loans_AB_predicted_PM.csv"
    with open(output_file, "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "days_until_funded_PM"])

        for features in prediction_data:
            loan_id = features["ID"]
            prediction = predict(best_tree, features)
            writer.writerow([loan_id, round(prediction, 2)])

    print(f"\nPredictions written to {output_file}")
    print("Done!")
