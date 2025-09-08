install.packages("dplyr")
library(dplyr)

install.packages("stringr")
library(stringr)

set.seed(2417)
##.  2417 is just a number (the seed value) that the seed ensures that any random process (like data splitting, shuffling, sampling, bootstrapping, etc.) will produce the same result every time you run the code.

#------------------------------------------------------------------
#                     READING THE DATA
#------------------------------------------------------------------

spam <- read.csv("/home/matlab/Downloads/spam.csv",  header = TRUE, check.names = FALSE)

str(spam)

spam <- spam[, 1:2] %>%        
  rename(label = v1, msg = v2)
# This selects only the first 2 columns of the data frame spam.Here column 1 = v1 (label: "ham"/"spam"), column 2 = v2 (the SMS text).
#  The remaining columns (3–5), which were just empty, get dropped.
# '%>%' - passes the result of the left-hand side (spam[, 1:2]) into the function on the right (rename())
# 'rename' - renames as'new_name = old_name'

install.packages("rsample")
library(rsample)
# In R, rsample is a package within the tidymodels ecosystem that provides a comprehensive infrastructure for creating and managing resampling objects

split <- rsample::initial_split(spam, strata = label)
train_spam <- rsample::training(split)
test_spam <- rsample::testing(split)

prop.table(table(train_spam$label))

prop.table(table(test_spam$label))

#-------------------------------------------------------------------------------------------------------------------------------------
#                   " TIDYING THE DATA "

#   To build a naïve Bayes classification we will need to clean up all the messages 
#  and split them into individual words, so we can then calculate the probabilities of the words to appear in each message category.
# To process the messages, we can build a function that takes a string as input and processes it so we get a tidy result.
#----------------------------------------------------------------------------------------------------------------------------------

string_cleaner <- function(text_vector) {
  tx <- text_vector %>%
    str_replace_all("[^[:alnum:] ]+", "") %>% ## '^ inside []' = “not” & '[:alnum:]' = letters + digits & " " = space allowed.
    str_to_lower() %>%
    str_replace_all("\\b(http|www.+)\\b", "_url_") %>%  ## Finds anything starting with http or www… and replaces it with _url_
    str_replace_all("\\b(\\d{7,})\\b", "_longnum_") %>% ## Finds long numbers (≥7 digits) and replaces them with _longnum_.
    str_split(" ") ## Splits each cleaned message into a vector of words (tokenization by space)
  
  tx <- lapply(tx, function(x) x[nchar(x) > 1])  ## “For each message (token list) in tx, remove any word that is only one character long. Return the cleaned list.”
  tx
}
### example if the INPUT: text_vector <- c("WIN a brand new car!!! Visit www.prize.com NOW!", 
#       "Call me at 9876543210 tomorrow :)")
##. Then OUTPUT : [1] "win"   "a"     "brand" "new"   "car"   "visit" "_url_" "now"
#.                [1] "call"      "me"        "at"        "_longnum_" "tomorrow"


train_spam <- train_spam %>%
  mutate(msg_list = string_cleaner(.$msg))

train_spam$msg_list[1:3]

##---------------------------------------------------------------------
#.  Building the Vocabulary
#---------------------------------------------------------------------------------------
## With the messages split into tidy words the next step is to calculate the probabilities of any given word appearing in each type of message, either spam or ham.
## The first step is to extract of all unique words in the dataset. This will come in handy really soon, as to calculate the probability of a word appearing in a category we need the amount of unique words.

vocab <- train_spam %>%
  select(msg_list) %>%
  unlist() %>%
  unique() %>%
  tibble::enframe(name = NULL, value = "word")

vocab

##---------------------------------------------------------------------
#.  Extracting all the tokenized words from 'ham' & 'spam' messages into one long vector
#-------------------------------------------------------------------------------------

ham_vocab <- train_spam %>%
  filter(label == "ham") %>%  # filters only the rows where the message label is "ham".
  select(msg_list) %>%        # Removes the label column, keeps only the tokens       
  tibble::deframe() %>%       # Converts this tibble/list-column into a simple unnamed list
  unlist()                    # Flattens the list into one long vector of words

spam_vocab <- train_spam %>%
  filter(label == "spam") %>%
  select(msg_list) %>%
  tibble::deframe() %>% ## 'deframe'reverses the column and row as in tibble
  unlist()

head(ham_vocab)

##----------------------------------------------------------------------------------------------------------
#  Building a vocabulary table that records how many times each word appears in 'ham' & 'spam' messages 
#--------------------------------------------------------------------------------------------------------
## Now we can count how often the words appear in each category and join that information to the previously extracted unique vocabulary.
vocab <- table(ham_vocab) %>%
  tibble::as_tibble() %>%
  rename(ham_n = n) %>%
  left_join(vocab, ., by = c("word" = "ham_vocab"))

vocab <- table(spam_vocab) %>%
  tibble::as_tibble() %>%
  rename(spam_n = n) %>%
  left_join(vocab, ., by = c("word" = "spam_vocab"))

vocab

#----------------------------------------------------------------------------------------------------------
#  Storing the vocabulary 'size' and 'total word counts' for 'ham' & 'spam'
#--------------------------------------------------------------------------------------------------------

## The next step is to turn these counts into some sort of probability as that is what we ultimately need for the classification.
word_n <- c("unique" = nrow(vocab),
            "ham" = length(ham_vocab),
            "spam" = length(spam_vocab))

class_probs <- prop.table(table(train_spam$label))

#----------------------------------------------------------------------------------------------------------
#  Defining a function that calculates smoothed (LaplacianS) word probabilities
#--------------------------------------------------------------------------------------------------------
# And then calculate the probability of a word appearing in a given category. 
# To do so we first set up a little helper function that relates 
#     the amount of words in the category to the amount of total words in the category 
#     and also adds Laplacian smoothing, ensuring that the result is never 0
word_probabilities <- function(word_n, category_n, vocab_n, smooth = 1) {
  prob <- (word_n + smooth) / (category_n + smooth * vocab_n)
  prob
}

#----------------------------------------------------------------------------------------------------------
#  Filling missing word counts with zero and then adding two new columns to the vocabulary
#          that store each word’s probability of appearing in ham and spam messages
#--------------------------------------------------------------------------------------------------------
vocab <- vocab %>%
  tidyr::replace_na(list(ham_n = 0, spam_n = 0)) %>%
  rowwise() %>%
  mutate(ham_prob = word_probabilities(
    ham_n, word_n["ham"], word_n["unique"])) %>%
  mutate(spam_prob = word_probabilities(
    spam_n, word_n["spam"], word_n["unique"])) %>%
  ungroup()

vocab

#------------------------------------------------------------------
#                     CLASSIFICATION
#------------------------------------------------------------------
#  We use another function which takes a raw message as input and ultimately returns a classification.
# The message, a data frame of probabilities (vocab in our case) and baseline probabilities for ham and spam messages.

classifier <- function(msg, prob_df, ham_p = 0.5, spam_p = 0.5) 
{
  clean_message <- string_cleaner(msg) %>% unlist()   # msg = "Free entry!!!"clean_message = c("free", "entry")
  
  probs <- sapply(clean_message, function(x) 
    {
    filter(prob_df, word == x) %>%
      select(ham_prob, spam_prob)
  })
#. For each word x in the message & Find its row in prob_df which is given
# as input to extract the ham_prob and spam_prob columns
# Finally sapply() collects these into a matrix (2 rows: ham_prob & spam_prob, columns = words) and assigned to probs
  
  if (!is.null(dim(probs))) 
    {
    ham_prob <- prod(unlist(as.numeric(probs[1, ])), na.rm = TRUE) # That’s exactly the chain rule product under the Naive Bayes assumption
    spam_prob <- prod(unlist(as.numeric(probs[2, ])), na.rm = TRUE)
    ham_prob <- ham_p * ham_prob  # ham_p and spam_p are prior probabilities (default 0.5 each).
                                  # This step adjusts the likelihood by the class prior.
    spam_prob <- spam_p * spam_prob
    #This block computes the Naive Bayes probability scores for a message being ham or spam, based on the words it contains
    if (ham_prob > spam_prob) 
      {
      classification <- "ham"
      } else if (ham_prob < spam_prob) 
        {
      classification <- "spam"
      } else 
        {
      classification <- "unknown"
      }
    } else  
      {
    classification <- "unknown"
      }
  classification
}

#------------------------------------------------------------------
#                     CLASSIFICATION ON TEST DATA
#------------------------------------------------------------------
spam_classification <- sapply(test_spam$msg,
                              function(x) classifier(x, vocab, class_probs["ham"],
                                                     class_probs["spam"]), USE.NAMES = FALSE)


#----------------------------------------------------------------------------------
#         Converting the true labels and predicted labels in test_spam into factors 
#. with the same levels (ham, spam, unknown) to enable proper comparison and evaluation
#---------------------------------------------------------------------------------------
install.packages("yardstick") # comprehensive set of tools for quantifying the performance of statistical and machine learning models
library(yardstick)
fct_levels <- c("ham", "spam", "unknown")

test_spam <- test_spam %>%
  mutate(label = factor(.$label, levels = fct_levels),
         .pred = factor(spam_classification, levels = fct_levels))

performance <- yardstick::metrics(test_spam, label, .pred)

performance
##. The result is in 'Accuracy' & 'Cohen Kappa' score
#.   Cohen's Kappa is a measure of agreement between two dependent categorical samples, 
#.                and use it whenever you want to know if two raters' measurements are in agreement.


