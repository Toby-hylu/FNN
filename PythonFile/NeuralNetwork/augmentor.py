import cv2
import numpy as np

''' ************************************************************************ '''
''' Define Augmentor Class ************************************************* '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Augmentor:
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args:  
    func: callable                     ,# - augment function
    name: str     =None                ,# - name of the augmentor
  )                                    :# Returns: None
    self.name = name if name is not None else func.__name__
    self.func = func
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __call__(self, image):
    return self.func(image)
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define Function Factories ********************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
def make_identity():                    # identity augment function
  def _identity(image): 
    return image
  return Augmentor(_identity, "identity")
# --------------------------------------#------------------------------------- #
def make_rotate(discrete=4):            # rotate augment function
  def _rotate(image):
    angle = np.random.choice([360.0 * k / n for k in range(1, n)])
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)
  return Augmentor(_rotate, f"rotate_discrete_{discrete}")
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_flip():                        # flip augment function
  def _flip_image(image): 
    return cv2.flip(image, 1)
  return Augmentor(_flip_image, "flip")
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_add_noise(std=0.1):            # noise augment function
  def _add_noise(image):
    noise = np.random.normal(0, std, image.shape)
    return np.clip(image + noise, 0, 1)
  return Augmentor(_add_noise, f"noise_{std}")
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_blur(kernel_size=5):           # gaussian blur augment function
  def _blur(image):
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
  return Augmentor(_blur, f"blur_{kernel_size}")
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_bright(delta=0.1):             # bright augment function
  def _bright(image):
    factor = 1 + np.random.uniform(-delta, delta)
    return np.clip(image * factor, 0, 1)
  return Augmentor(_bright, f"bright_{delta}")
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_contrast(delta=0.1):           # contrast augment function
  def _contrast(image):
    factor = 1 + np.random.uniform(-delta, delta)
    mean = np.mean(image, axis=(0, 1), keepdims=True)
    return np.clip((image - mean) * factor + mean, 0, 1)
  return Augmentor(_contrast, f"contrast_{delta}")
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_crop(crop_rate=0.1):           # crop augment function
  def _crop(image):
    h, w = image.shape[:2]
    crop_h = int(h * crop_rate)
    crop_w = int(w * crop_rate)
    y = np.random.randint(0, 1 + h - crop_h)
    x = np.random.randint(0, 1 + w - crop_w)
    return cv2.resize(image[y:y+crop_h, x:x+crop_w], (w, h))
  return Augmentor(_crop, f"crop_{crop_rate}")
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_color_shift(delta=0.1):        # color shift augment function
  def _color_shift(image):
    shift = np.random.uniform(-delta, delta, size=(1, 1, image.shape[2]))
    return np.clip(image + shift, 0, 1)
  return Augmentor(_color_shift, f"color_shift_{delta}")
# --------------------------------------#------------------------------------- #

identity = make_identity()
rotate = make_rotate()
flip = make_flip()
noise = make_add_noise()
blur = make_blur()