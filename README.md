![MagTrace: W7-X plasma boundary with Poincaré maps](docs/banner.png)

# MagTrace

MagTrace is a Julia code that follows magnetic field lines in stellarators and tokamaks, and charged particles in
vacuum stellarator fields.

In a fusion device, field lines should wind around the torus on closed, nested surfaces that hold the plasma.
Whether they do depends on the magnetic field. MagTrace starts from a field on a cylindrical grid (a MAKEGRID
`mgrid` file), follows field lines for many turns around the torus, and shows where good surfaces exist and
where they break up into islands or chaotic regions. It then measures how well the surfaces confine particles.
