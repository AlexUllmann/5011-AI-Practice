import sys
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector as selector
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.compose import make_column_selector
from sklearn.model_selection import KFold
#from ConfigSpace import Configuration, ConfigurationSpace
#from smac import HyperparameterOptimizationFacade, Scenario
from sklearn.svm import SVC
import numpy as np
import matplotlib as mp
from sklearn.model_selection import cross_val_score
pd.options.mode.chained_assignment = None
import warnings
warnings.filterwarnings("ignore")
import string
from sklearn.metrics import recall_score



#############
#read in arguments
#############

model_list = ["LogisticRegression", "RandomForestClassifier", "GradientBoostingClassifier", "HistGradientBoostingClassifier", "MLPClassifier"]
categorical_list = ["OneHotEncoder", "TargetEncoder", "OrdinalEncoder"]
numerical_list = ["StandardScaler", "None"]


num_arguments = len(sys.argv)
if num_arguments != 8:
    sys.stdout.write("please pass the right amount of arguments")
else:
    train_input_file = sys.argv[1] 
    train_labels_file = sys.argv[2] 
    test_input_file = sys.argv[3]
    numerical_preprocessing = sys.argv[4]
    categorical_preprocessing = sys.argv[5]
    model_type = sys.argv[6]
    test_prediction_output_file = sys.argv[7]


#############
#create dataframes
#############

train_comp_input = pd.read_csv(train_input_file)
test_comp_input = pd.read_csv(test_input_file)
train_comp_labels = pd.read_csv(train_labels_file)
ids = test_comp_input["id"]
#############
#basic column dropping
#############
train_comp_input.drop(["extraction_type_group", "extraction_type", "management","payment",
                           "water_quality","quantity","source","source_type","waterpoint_type",
                           "recorded_by","id"], axis=1, inplace=True)
test_comp_input.drop(["extraction_type_group", "extraction_type", "management","payment",
                           "water_quality","quantity","source","source_type","waterpoint_type",
                           "recorded_by","id"], axis=1, inplace=True)
#group and type (extraction) have brand names mixed in inconsistently
#these are all sort of duplicate columns. I chose to keep the rightmost ones as they looked the best processed in the spreadsheet
#recorded by has only one value across all tuples so I can safely drop it
# also going off of the info on the competition:
#https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/page/25/
train_comp_input['construction_year'] = train_comp_input['construction_year'].astype('float64').astype(int)
test_comp_input['construction_year'] = test_comp_input['construction_year'].astype('float64').astype(int)
train_comp_input.loc[train_comp_input["construction_year"] < 1, "construction_year"] = np.nan
test_comp_input.loc[train_comp_input["construction_year"] < 1, "construction_year"] = np.nan
#this makes life easier later: mean ignores nan and we can dropna
train_comp_labels= train_comp_labels["status_group"]

#############
#region processing, proof & dropping
#############

#exploring the data_set shows suspicious behaviour
#the naming of the column might imply a relationship between region and region_code 
#a quick google search reveals the values for the lga column are districts, so one might reasonably assume a relationship to district codes
#tanzania is split hierarchically. There are 31 regions and 184 districts. Districts are divided into wards. There are also subdivisions
#we would reasonably expect that calling nunique() reflects this hierarchy
#we call it on the string columns
"""print(train_comp_input["region"].nunique())
print(train_comp_input["lga"].nunique())
print(train_comp_input["ward"].nunique())
print(train_comp_input["subvillage"].nunique())
print("--------")"""

#this reflects the hierarchy of the divisions
#now we call it on the codes
"""print(train_comp_input["region_code"].nunique())
print(train_comp_input["district_code"].nunique())"""

#if the codes reflected the true hierarchy, there can be at most as many district codes as region codes
#we should not trust the codes, and don't need to, since the strings do a good enough job anyways
#we therefore drop the following:
train_comp_input.drop(["region_code","district_code"], axis=1, inplace = True)
test_comp_input.drop(["region_code","district_code"], axis=1, inplace = True)

def remove_punctuations(text):
    return text.translate(None, string.punctuation)

def is_fully_non_numeric(series):
    return series.apply(lambda x: isinstance(x, str) and not x.isnumeric()).all()

# Step 1: Convert only **fully non-numeric** categorical columns to lowercase
for col in train_comp_input.columns:
    if train_comp_input[col].dtype == "object" and is_fully_non_numeric(train_comp_input[col]):
        train_comp_input[col] = train_comp_input[col].str.lower().str.replace('[^\w]','')

for col in test_comp_input.columns:
    if test_comp_input[col].dtype == "object" and is_fully_non_numeric(test_comp_input[col]):
        test_comp_input[col] = test_comp_input[col].str.lower().str.replace('[^\w]','')


"""for col in train_comp_input.select_dtypes(include=['object', 'category']).columns:
    if not train_comp_input[col].str.isnumeric().all():
        train_comp_input[col] = train_comp_input[col].str.lower()
for col in test_comp_input.select_dtypes(include=['object', 'category']).columns:
    if not test_comp_input[col].str.isnumeric().all():
        test_comp_input[col] = test_comp_input[col].str.lower()"""

#############
#handling missing values, pre split where we infer only from tuple
#############

 #scheme_management - Who operates the waterpoint
#scheme_name - Who operates the waterpoint
#this info is given for these two columns on the competition website
#just looking at the head it seems like the first is some larger entity and the right is some smaller entity perhaps hired
#i will therefore use the left column to fill the right
#print("----------------------")
#print(train_comp_input["scheme_management"].nunique())
#print(train_comp_input["scheme_name"].nunique())

train_comp_input.fillna({"scheme_management":"unknown",
                                "scheme_name":train_comp_input["scheme_management"].astype(str) + " unknown"}
                                , inplace = True)
test_comp_input.fillna({"scheme_management":"unknown",
                                "scheme_name":test_comp_input["scheme_management"].astype(str) + " unknown"}
                                , inplace = True)


#we also know that all subvillages belong to a ward, so we can use information on wards to group subvillages we don@t know the name of
train_comp_input.fillna({"subvillage":train_comp_input["ward"].astype(str) + " unknown"}, inplace = True)
test_comp_input.fillna({"subvillage":test_comp_input["ward"].astype(str) + " unknown"}, inplace = True)

#some funders are unknown we groupt these
#print("----------------------")
#print(train_comp_input["funder"].nunique())
#print(train_comp_input["installer"].nunique())
match_count = (train_comp_input['funder'] == train_comp_input['installer']).sum()
#print(f"Number of matching values: {match_count}")
train_comp_input.fillna({"funder":"unknown"}, inplace = True)
test_comp_input.fillna({"funder":"unknown"}, inplace = True)

#we can also see that funders are also installers, so where we have no information on installers, we group them by funders
#as we did for subvillage
train_comp_input.fillna({"installer":train_comp_input["funder"].astype(str) + " unknown"}, inplace = True)
test_comp_input.fillna({"installer":test_comp_input["funder"].astype(str) + " unknown"}, inplace = True)

#there are very few wpt_name missing, so we can drop the empty values without concern
train_comp_input.fillna({'wpt_name':"none"},inplace = True)
test_comp_input.fillna({'wpt_name':"none"},inplace = True)

#lastly we have two boolean columns: permit and public_meeting
#they are both similar in that they represent the existence of something
#a conservative approach might be to encode unknow value for permit/meeting as false.
#to some extent this makes sense: it make smore sense to assume the non-existence of something until you've seen it
#another approach would be to fill with the mode. In both cases this would mean to fill with true
#the dataset definetely has more trues, so I feel like i am tampering less if i fill with true
#train_competition_input.fillna({"public_meeting":"True","permit":"True"}, inplace = True)
train_comp_input.fillna({"public_meeting":"True","permit":"True"}, inplace = True)
train_comp_input['public_meeting'] = train_comp_input['public_meeting'].astype(str)
train_comp_input['permit'] = train_comp_input['permit'].astype(str)

test_comp_input.fillna({"public_meeting":"True","permit":"True"}, inplace = True)
test_comp_input['public_meeting'] = test_comp_input['public_meeting'].astype(str)
test_comp_input['permit'] = test_comp_input['permit'].astype(str)

#there is more preprocessing to be done with construction_year and recorded_year, but we will do that after the train and test split
#this is because we would otherwise leak information between the sets
#now we call split
kf = KFold(n_splits = 5)
kf.get_n_splits(train_comp_input)
splits = list(kf.split(train_comp_input))


    
    
#############
#specified categorical preprocessing (scaler)
#############
model_map = {
    "LogisticRegression": LogisticRegression(verbose = 2, class_weight = "balanced"),
    "RandomForestClassifier": RandomForestClassifier(verbose = 2, class_weight = "balanced"),
    "GradientBoostingClassifier": GradientBoostingClassifier(verbose = 2),
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier(verbose = 2, class_weight = "balanced"),
    "MLPClassifier": MLPClassifier(solver = "adam", learning_rate = "adaptive"),
}
model = model_map.get(model_type)
encoder_map = {
    "OneHotEncoder": OneHotEncoder(handle_unknown="ignore"),
    "TargetEncoder": TargetEncoder(),
    "OrdinalEncoder": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value= -1)
}
encoder = encoder_map.get(categorical_preprocessing)

if model_type == "MLPClassifier" and categorical_preprocessing == "OneHotEncoder":
    encoder = OneHotEncoder(handle_unknown="ignore", max_categories = 10)
    model = MLPClassifier(solver = "adam", learning_rate = "adaptive", hidden_layer_sizes = 5, alpha = 0.001)

if model_type == "RandomForestClassifier" and categorical_preprocessing == "OneHotEncoder":
    encoder = OneHotEncoder(handle_unknown="ignore", max_categories = 1000)




#if model_type == "HistGradientBoostingClassifier" and categorical_preprocessing == "OneHotEncoder":
    #encoder = OneHotEncoder(handle_unknown="ignore", max_categories = 10)
#############
#specified numerical preprocessing (scaler)
#############
if numerical_preprocessing == "StandardScaler":
    scaler = StandardScaler()
    preprocessor = ColumnTransformer(
            transformers = [
                ("num",scaler, selector(dtype_include = ["float64","int64"])),
                ("cat",encoder, selector(dtype_include = ["object"])),
                ],
    verbose = False)
elif numerical_preprocessing == "None":
    preprocessor = ColumnTransformer(
            [("cat", encoder, selector(dtype_include=["object"])),
            ],
    verbose = False)

#############
#specified model
#############


fold_scores = []
fold_recall_scores = []

#############
#defining a function for in fold preprocessing
#############
"""def infoldpreprocessing(X_fold):
    #now is the payoff for replacing 0 with nan as it makes this easier
    #we could have jsut replaced all years with the median year
    #my guess is we gain information by replacing with funders mean construction year
    funder_mean_year = X_fold.groupby("funder")["construction_year"].mean()
    X_fold["construction_year"].fillna(X_fold["funder"].map(funder_mean_year), inplace = True)

    emptymean = funder_mean_year.mean()
    X_fold["construction_year"].fillna({"funder":emptymean}, inplace = True)
    # this is necesary for when there are no values for any of a funder group. Then we fall back to taking the original mean

    #and we process the entrydate too
    X_fold["datetime"] = pd.to_datetime(X_fold["date_recorded"], format = "mixed")
    lowest_date = X_fold["datetime"].min()
    X_fold["days_elapsed"] = (X_fold["datetime"] - lowest_date)
    X_fold["days_elapsed_number"] = X_fold["days_elapsed"].dt.days
    X_fold.drop(columns = ["datetime","date_recorded","days_elapsed"], inplace = True)
    return(X_fold)"""

def infoldpreprocessing(X_fold):
    
    mean_year = X_fold["construction_year"].mean()
    funder_mean_year = X_fold.groupby("funder")["construction_year"].mean()
    X_fold["construction_year"].fillna(X_fold["funder"].map(funder_mean_year), inplace = True)
    X_fold["construction_year"].fillna(mean_year, inplace=True)
    # this is necesary for when there are no values for any of a funder group. Then we fall back to taking the original mean

    #and we process the entrydate too (for X_train)
    X_fold["datetime"] = pd.to_datetime(X_fold["date_recorded"], format = "mixed")
    lowest_date = X_fold["datetime"].min()
    X_fold["days_elapsed"] = (X_fold["datetime"] - lowest_date)
    X_fold["days_elapsed_number"] = X_fold["days_elapsed"].dt.days
    X_fold.drop(columns = ["datetime","date_recorded","days_elapsed"], inplace = True)
    return(X_fold)

#############
#going into the folds to apply the specified preprocessing and the above function
#############
for train_index, val_index in kf.split(train_comp_input):
    X_train_fold, X_val_fold = train_comp_input.iloc[train_index], train_comp_input.iloc[val_index]
    y_train_fold, y_val_fold = train_comp_labels.iloc[train_index], train_comp_labels.iloc[val_index]

    X_train_fold = infoldpreprocessing(X_train_fold)
    X_val_fold = infoldpreprocessing(X_val_fold)
    

    
    preprocessor.fit(X_train_fold, y_train_fold)
    X_train_fold = preprocessor.transform(X_train_fold)

    
    X_val_fold = preprocessor.transform(X_val_fold)
    if model_type == "HistGradientBoostingClassifier" and categorical_preprocessing == "OneHotEncoder":
        model = HistGradientBoostingClassifier(max_iter=20, max_depth=10,learning_rate= 0.1, max_leaf_nodes=50,max_bins = 50, min_samples_leaf = 30,l2_regularization=1.0, verbose = 2)
        encoder = OneHotEncoder(handle_unknown="ignore", max_categories = 10)
        X_train_fold = X_train_fold.toarray()
        X_val_fold = X_val_fold.toarray()

    model.fit(X_train_fold, y_train_fold)
    score = model.score(X_val_fold, y_val_fold)
    pred = model.predict(X_val_fold)
    recall = recall_score(pred, y_val_fold, average= None, labels = ["functional", "non functional", "functional needs repair"])
    fold_recall_scores.append(recall)
    fold_scores.append(score)


print(fold_scores)
print(fold_recall_scores)
#sys.stdout.write(np.mean(fold_scores))

#print(np.mean(fold_scores))




#scores = cross_val_score(model, train_comp_input, train_comp_labels, cv=splits)


#############
#prediction
#############
"""print("now, train model on whole dataset using bootstrap aggergating for best test scores")
from sklearn.ensemble import BaggingClassifier
BC = BaggingClassifier(model, n_estimators = 5)
infoldpreprocessing(train_comp_input)
infoldpreprocessing(test_comp_input)
preprocessor.fit(train_comp_input, train_comp_labels)
train_comp_input = preprocessor.transform(train_comp_input)
test_comp_input = preprocessor.transform(test_comp_input)

if model_type == "HistGradientBoostingClassifier" and categorical_preprocessing == "OneHotEncoder":
        model = HistGradientBoostingClassifier(max_iter=20, max_depth=10,learning_rate= 0.1, max_leaf_nodes=50,max_bins = 50, min_samples_leaf = 30,l2_regularization=1.0, verbose = 2)
        encoder = OneHotEncoder(handle_unknown="ignore", max_categories = 10)
        train_comp_input = train_comp_input.toarray()
        test_comp_input = test_comp_input.toarray()

BC.fit(train_comp_input, train_comp_labels)
#score = model.score(X_val_fold, y_val_fold)
print("the score is:")
#but first we must do the processing for the test input that we did within the folds for the train input
BC_predictions = BC.predict(test_comp_input)
predictions = pd.DataFrame(BC_predictions, columns=["status_group"])
print(test_comp_input)
predictions.insert(0, "id", ids)
predictions.to_csv(test_prediction_output_file, index=False)"""



