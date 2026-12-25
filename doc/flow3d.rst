Averaged flow in 3D, and films of it
====================================

:mod:`flowtracks.flow3d` shows an averaged flow field in a window, step by step
(for example phase by phase), and films it. It is plain Python and needs the
``vtk`` extra, which also installs the video encoder:

.. code:: bash

   pip install "flowtracks[vtk]"

.. image:: _static/flow3d.png
   :alt: Streamlines of an invented swirling flow, coloured by speed

Open the window
---------------

Give it the folder with the ``.vti`` or ``.vtr`` files written by
:func:`flowtracks.writers.write_eulerian_series` (grid in metres). In Python:

.. code:: python

   from flowtracks.flow3d import view

   view("vtk_output")

or as a command:

.. code:: bash

   postptv-flow3d vtk_output

Turn with the mouse and zoom with the wheel. Choose the step with the slider or
the keys. Click once inside the window first, so that it receives the keys.

=========  ==========================================================
Key        What it does
=========  ==========================================================
``l``      streamlines, coloured by speed
``a``      arrows
``x``      speed in the middle z plane
``t``      turbulent energy (``TKE_pooled`` or ``TKE``) in that plane
``n``      next step
``b``      back one step
``m``      starts a film, and stops it
``q``      closes the window
=========  ==========================================================

Steps and cells without data are left out. The grey surface is the region where
particles were measured, not the real wall.

Record a film
-------------

1. Turn the view and choose the step to begin with.
2. Press ``m``. The title of the window changes to *RECORDING - m stops*.
3. Do what the film should show.
4. Press ``m`` again. The full path of the film is printed.

You can make several films in one session. Closing the window also finishes a
film.

The film is an ``.mp4`` in real time, 25 pictures per second. It shows only the
picture in the window: no mouse pointer, no list of keys, no sound. It is saved
in the current folder under the date and time. To name it:

.. code:: python

   view("vtk_output", record="flow.mp4")

.. code:: bash

   postptv-flow3d vtk_output --record flow.mp4

This does not start the film; ``m`` does. An existing file is never replaced:
the next film becomes ``flow_2.mp4``.

Try it without data
-------------------

This writes four phases of an invented swirling flow and opens them:

.. literalinclude:: ../examples/flow3d_demo.py
   :language: python

Pictures without a window
-------------------------

.. code:: python

   from flowtracks.flow3d import FlowViewer, load_series

   viewer = FlowViewer(load_series("vtk_output"), off_screen=True)
   viewer.set_mode("arrows")
   viewer.go(2)  # the third step with data
   viewer.plot.screenshot("arrows.png")

Reference
---------

.. automodule:: flowtracks.flow3d
   :members:
