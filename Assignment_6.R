install.packages("keras")
install.packages("R6")
install.packages("tensorflow")


library(keras)
library(tensorflow)
library(R6)

# Define the CNN classifier using an R6 class
FashionCNN <- R6Class("FashionCNN",
                      public = list(
                        x_train = NULL, y_train = NULL,
                        x_test = NULL, y_test = NULL,
                        model = NULL,
                        class_names = c('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                                        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'),
                        
                        # Method to load and preprocess data
                        load_and_preprocess_data = function() {
                          cat("Loading Fashion MNIST dataset...\n")
                          fashion_mnist <- dataset_fashion_mnist()
                          self$x_train <- fashion_mnist$train$x
                          self$y_train <- fashion_mnist$train$y
                          self$x_test <- fashion_mnist$test$x
                          self$y_test <- fashion_mnist$test$y
                          
                          # Reshape and normalize data
                          self$x_train <- array_reshape(self$x_train, c(60000, 28, 28, 1)) / 255
                          self$x_test <- array_reshape(self$x_test, c(10000, 28, 28, 1)) / 255
                          
                          cat("Training data shape:", dim(self$x_train), "\n")
                          cat("Test data shape:", dim(self$x_test), "\n")
                        },
                        
                        # Method to build the 6-layer CNN model
                        build_model = function() {
                          cat("\nBuilding the 6-layer CNN model...\n")
                          self$model <- keras_model_sequential() %>%
                            # Layer 1: Convolutional layer
                            layer_conv_2d(filters = 32, kernel_size = c(3,3), activation = 'relu', input_shape = c(28,28,1)) %>%
                            # Layer 2: Pooling layer
                            layer_max_pooling_2d(pool_size = c(2,2)) %>%
                            # Layer 3: Convolutional layer
                            layer_conv_2d(filters = 64, kernel_size = c(3,3), activation = 'relu') %>%
                            # Layer 4: Flattening layer
                            layer_flatten() %>%
                            # Layer 5: Dense (hidden) layer
                            layer_dense(units = 128, activation = 'relu') %>%
                            # Layer 6: Dense (output) layer
                            layer_dense(units = 10, activation = 'softmax')
                          
                          summary(self$model)
                        },
                        
                        # Method to train the model
                        train = function(epochs = 10, batch_size = 64) {
                          cat("\nTraining the model...\n")
                          self$model %>% compile(
                            optimizer = 'adam',
                            loss = 'sparse_categorical_crossentropy',
                            metrics = c('accuracy')
                          )
                          
                          self$model %>% fit(
                            self$x_train, self$y_train,
                            epochs = epochs,
                            batch_size = batch_size,
                            validation_split = 0.1
                          )
                        },
                        
                        # Method to evaluate the model
                        evaluate = function() {
                          cat("\nEvaluating the model...\n")
                          score <- self$model %>% evaluate(self$x_test, self$y_test)
                          cat(sprintf('Test loss: %f\n', score$loss))
                          cat(sprintf('Test accuracy: %f\n', score$acc))
                        },
                        
                        # Method to predict a single image
                        predict_image = function(index) {
                          # Select the image and add a batch dimension
                          img <- self$x_test[index, , , , drop = FALSE]
                          true_label_index <- self$y_test[index] + 1 # R is 1-indexed
                          
                          # Make prediction
                          pred <- self$model %>% predict(img)
                          predicted_label_index <- which.max(pred)
                          
                          # Plot the image (if in an interactive session)
                          par(mar = c(1, 1, 2, 1))
                          image(t(apply(img[1, , , 1], 2, rev)), col = gray.colors(255),
                                main = paste("True:", self$class_names[true_label_index]),
                                xlab = paste("Prediction:", self$class_names[predicted_label_index]),
                                axes = FALSE)
                          
                          cat(paste("\nPrediction for image index", index, "\n"))
                          cat("---------------------------\n")
                          cat("True Label:", self$class_names[true_label_index], "\n")
                          cat("Predicted Label:", self$class_names[predicted_label_index], "\n")
                        }
                      )
)

# Main execution block
main <- function() {
  classifier <- FashionCNN$new()
  classifier$load_and_preprocess_data()
  classifier$build_model()
  classifier$train(epochs = 5) # Using 5 epochs for a quick demonstration
  classifier$evaluate()
  
  # Make predictions for two images
  classifier$predict_image(index = 25)
  classifier$predict_image(index = 99)
}

# Run the main function
main()


