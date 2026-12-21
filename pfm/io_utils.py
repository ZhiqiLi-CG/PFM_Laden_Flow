import numpy as np
import os
import matplotlib.pyplot as plt
from vtk.util import numpy_support
import vtk
from .particle_vtk import write_to_vtk


def write_field(img, outdir, i, vmin=0, vmax=1):
    array = img[:, :, np.newaxis]
    scale_x = array.shape[0]
    scale_y = array.shape[1]
    array = np.transpose(array, (1, 0, 2))
    x_to_y = array.shape[1] / array.shape[0]
    y_size = 7
    fig = plt.figure(num=1, figsize=(x_to_y * y_size + 1, y_size), clear=True)
    ax = fig.add_subplot()
    ax.set_xlim([0, array.shape[1]])
    ax.set_ylim([0, array.shape[0]])
    cmap = "jet"
    p = ax.imshow(array, alpha=0.4, cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(p, fraction=0.046, pad=0.04)
    plt.text(0.87 * scale_x, 0.87 * scale_y, str(i), fontsize=20, color="red")
    fig.savefig(os.path.join(outdir, "{:03d}.jpg".format(i)), dpi=512 // 8)


def write_w_and_solid(w_numpy, smoke_numpy, outdir, i):
    data = w_numpy.squeeze()
    smoke_data = smoke_numpy.squeeze()
    imageData = vtk.vtkImageData()
    imageData.SetDimensions(data.shape)
    imageData.SetOrigin(0, 0, 0)
    imageData.SetSpacing(1, 1, 1)
    vtkDataArray = numpy_support.numpy_to_vtk(data.ravel(order="F"), deep=True)
    vtkDataArray.SetName("vorticity")
    imageData.GetPointData().SetScalars(vtkDataArray)
    smokeDataArray = numpy_support.numpy_to_vtk(smoke_data.ravel(order="F"), deep=True)
    smokeDataArray.SetName("solid")
    imageData.GetPointData().AddArray(smokeDataArray)
    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(os.path.join(outdir, "field_{:03d}.vti".format(i)))
    writer.SetInputData(imageData)
    writer.Write()


def write_w_and_laden(w_numpy, pu_numpy, laden_numpy, outdir, i):
    data = w_numpy.squeeze()
    data2 = pu_numpy.squeeze()
    smoke_data = laden_numpy.squeeze()
    imageData = vtk.vtkImageData()
    imageData.SetDimensions(data.shape)
    imageData.SetOrigin(0, 0, 0)
    imageData.SetSpacing(1, 1, 1)
    vtkDataArray = numpy_support.numpy_to_vtk(data.ravel(order="F"), deep=True)
    vtkDataArray.SetName("vorticity")
    imageData.GetPointData().SetScalars(vtkDataArray)
    puDataArray = numpy_support.numpy_to_vtk(data2.ravel(order="F"), deep=True)
    puDataArray.SetName("pvelocity")
    imageData.GetPointData().AddArray(puDataArray)
    smokeDataArray = numpy_support.numpy_to_vtk(smoke_data.ravel(order="F"), deep=True)
    smokeDataArray.SetName("sediment")
    imageData.GetPointData().AddArray(smokeDataArray)
    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(os.path.join(outdir, "field_{:03d}.vti".format(i)))
    writer.SetInputData(imageData)
    writer.Write()


def write_w_and_laden_particles(pos, outdir, i, laden_particle_num):
    write_to_vtk(
        pos.to_numpy()[:laden_particle_num, :], scalar_data={}, vector_data={}, file_path=os.path.join(outdir, "field_{:03d}".format(i)), dim=3
    )
