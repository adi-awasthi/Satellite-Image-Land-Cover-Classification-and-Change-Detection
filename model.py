import tensorflow as tf
from tensorflow.keras import layers, Model

def double_conv_block(x, num_filters):
    """
    Applies two consecutive 3x3 Conv2D layers, each followed by a ReLU activation.
    This helps the network learn complex features from the input tensor.
    
    Parameters:
        x (tensor): Input Keras tensor.
        num_filters (int): The number of convolutional filters to learn.
        
    Returns:
        tensor: The output tensor after two convolutions and activations.
    """
    # First Convolution: 3x3 kernel, same padding
    x = layers.Conv2D(num_filters, kernel_size=3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    
    # Second Convolution: 3x3 kernel, same padding
    x = layers.Conv2D(num_filters, kernel_size=3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    
    return x


def encoder_block(x, num_filters):
    """
    An encoder block represents one step down the contracting path of the U-Net.
    It extracts features using double_conv_block and downsamples the feature map.
    
    Parameters:
        x (tensor): Input Keras tensor.
        num_filters (int): Number of filters for the convolutional layers.
        
    Returns:
        tuple: (skip_connection_features, pooled_output)
            - skip_connection_features: High-resolution map to copy to the decoder.
            - pooled_output: The downsampled map to pass deeper into the network.
    """
    # Extract features using the double convolution block
    skip_connection_features = double_conv_block(x, num_filters)
    
    # Reduce spatial dimensions by half using 2x2 MaxPooling
    pooled_output = layers.MaxPooling2D(pool_size=(2, 2))(skip_connection_features)
    
    return skip_connection_features, pooled_output


def decoder_block(x, skip_connection_features, num_filters):
    """
    A decoder block represents one step up the expanding path of the U-Net.
    It upsamples the low-resolution features, concatenates them with the 
    high-resolution skip connection features from the encoder, and applies convolutions.
    
    Parameters:
        x (tensor): Input Keras tensor from the previous layer.
        skip_connection_features (tensor): Matching feature map from the encoder.
        num_filters (int): Number of filters for the convolutional layers.
        
    Returns:
        tensor: The refined, upsampled feature map.
    """
    # Upsample the feature map spatial dimensions (doubling height and width)
    # Using Conv2DTranspose with 2x2 stride
    x = layers.Conv2DTranspose(num_filters, kernel_size=2, strides=(2, 2), padding="same")(x)
    
    # Concatenate the upsampled features with the encoder's skip connection features
    # Axis=-1 concatenates along the channel dimension (last axis)
    x = layers.Concatenate(axis=-1)([x, skip_connection_features])
    
    # Apply double convolutions to combine and refine the concatenated features
    x = double_conv_block(x, num_filters)
    
    return x


def build_unet(input_shape=(256, 256, 3), num_classes=7):
    """
    Assembles the complete U-Net architecture.
    
    Parameters:
        input_shape (tuple): The spatial shape of the input image, defaults to (256, 256, 3).
        num_classes (int): The number of output segmentation classes, defaults to 7.
        
    Returns:
        Model: A Keras Model object representing the complete U-Net network.
    """
    # Define the input layer of Keras Functional API
    inputs = layers.Input(shape=input_shape)
    
    # ==========================================
    # ENCODER (Contracting Path)
    # ==========================================
    # Block 1: Input size 256x256 -> outputs 256x256 (skip) and pooled 128x128
    skip1, pool1 = encoder_block(inputs, 32)
    
    # Block 2: input 128x128 -> outputs 128x128 (skip) and pooled 64x64
    skip2, pool2 = encoder_block(pool1, 64)
    
    # Block 3: input 64x64 -> outputs 64x64 (skip) and pooled 32x32
    skip3, pool3 = encoder_block(pool2, 128)
    
    # Block 4: input 32x32 -> outputs 32x32 (skip) and pooled 16x16
    skip4, pool4 = encoder_block(pool3, 256)
    
    # ==========================================
    # BOTTLENECK
    # ==========================================
    # Input size 16x16. We apply double convolution with 512 filters.
    bottleneck = double_conv_block(pool4, 512)
    
    # Add a Dropout layer with a rate of 0.3 to reduce overfitting
    bottleneck = layers.Dropout(rate=0.3)(bottleneck)
    
    # ==========================================
    # DECODER (Expanding Path)
    # ==========================================
    # Block 1: upsamples bottleneck (16x16) to 32x32, merges with skip4 (32x32)
    dec1 = decoder_block(bottleneck, skip4, 256)
    
    # Block 2: upsamples dec1 (32x32) to 64x64, merges with skip3 (64x64)
    dec2 = decoder_block(dec1, skip3, 128)
    
    # Block 3: upsamples dec2 (64x64) to 128x128, merges with skip2 (128x128)
    dec3 = decoder_block(dec2, skip2, 64)
    
    # Block 4: upsamples dec3 (128x128) to 256x256, merges with skip1 (256x256)
    dec4 = decoder_block(dec3, skip1, 32)
    
    # ==========================================
    # OUTPUT LAYER
    # ==========================================
    # 1x1 Convolution to reduce the 32 channels to num_classes channels
    # Softmax activation guarantees that outputs are pixel-wise class probabilities
    outputs = layers.Conv2D(
        num_classes,
        kernel_size=1,
        padding="same",
        activation="softmax"
    )(dec4)
    
    # Construct and return Keras Model
    model = Model(inputs=inputs, outputs=outputs, name="U-Net")
    return model
