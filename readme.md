-> dowloaded the dataset from hugging face
-> do basic analysis
-> train model on baseline model wioth current features
-> curertn features not enough
-> find 30 sec clips preview
-> used thread to downoad mmultiple at once
-> 15 k songs selected from original set
-> now to exclude the other songs
-> extracted features using liberosa
-> added features to new dataset
-> new features correspond more to popularity chjeck
-> the new features dont help with popularity but could help with genere
-> now need to create new file to predict clustering
-> ran random forest for popularity. not very good
-> add new col for artist info and check ie no of artists
-> HistGB
-> sort popularity for high mid and low instead of number
-> adding artist_songs, album_tracks and n_artists improved accuracy
-> pca for reducing no of features to 30 didnt help and Spotify columns with mp3 didnt show much improvement either
-> random forest and HistGB are about equal Tuning and gradient boosting gave no real advantage here.
-> verified popularity sdcore using deezer metadata
-> keep lgb for ectat matching and random ofroest to predict into easy mid and hard

flwas ->
--new audio clips add nothing to popularity . keep on hold do clustering

todo
add clusturing -> done
add popularity prediction-> done
add music recommendation
check mashup possibility

python genre_predictor.py predict "Jason Mraz" "I'm Yours"
python popularity_model.py predict "Jason Mraz" "I'm Yours"

-- change text to numerical test other models 
-- standardize the fearutes 
-- genre prediction baseline model based on artist and genre of artist 
-- try regression as well 
