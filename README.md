# WindTunnel

A simple 3D wind tunnel simulation using the Lattice Boltzmann Method (LBM).

I made this app to learn how simulation software works and how to write Julia code.

![Screenshot](screenshot.png)

## Features

- Real-time 3D airflow with streamlines colored by speed
- Drag coefficient calculation
- Custom `.stl` models
- Adjustable wind speed

## Usage

Requires Julia 1.13 or newer (1.x).

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # install dependencies
julia --project=. src/Symulacja.jl                    # start
```

## Your own models

Put an `.stl` file into the `modele/` folder and choose it from the list in the app,
or drag the file onto the window. Wind blows along the x axis. Use the
"Obróć" (rotate) buttons to turn the model.

## Limitations

The grid is small (96×48×48) and the flow is slow and laminar, so the drag
coefficient is only approximate. Good for comparing shapes, not for real engineering.

## Note

The code uses English function names and Polish comments. The interface is in Polish.
Claude helped me write this code and understand how to write Julia.
