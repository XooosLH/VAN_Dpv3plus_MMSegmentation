from skimage import io, feature
image = io.imread(r'F:\testimages\274.jpg', as_gray=True)
edges = feature.canny(image, sigma=1.5)  # sigma控制高斯模糊强度
io.imsave('edges.jpg', edges)