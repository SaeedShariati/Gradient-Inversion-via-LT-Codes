peeling_attack.py has the common functionality needed for expermients. compare_modes.py, compares all combinations of specified configurations, and generates CSVs for their tables. average_seeds.py averages tables for different seeds.

./val_only is the where the validation set of the ImageNet dataset needs to be placed, which is then divided into train and test by imagenet_test_labels.csv and imagenet_train_labels.csv. (The reason the validation set was used is the smaller size, you can get it here: https://drive.google.com/file/d/11y6w972cZafIEtZa5Eqytcqco3gu1jdN/view?usp=sharing)
