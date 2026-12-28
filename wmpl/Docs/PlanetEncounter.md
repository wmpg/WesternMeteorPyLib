# Entry speed at another planet

`wmpl.Utils.PlanetEncounter` computes how fast a meteoroid on a known heliocentric orbit would enter the
atmosphere of Venus, the Earth or Mars. It is the first step of simulating a meteor observed on the Earth
[on another planet](MetSim.md#simulating-a-meteor-on-another-planet).

```
python -m wmpl.Utils.PlanetEncounter 1.58 0.366 23.5 --planet mars
```

The numbers are the semi-major axis (AU), the eccentricity and the inclination (deg). This is the orbit of the
Golden meteorite:

```
Entry speed on a circular orbit of Mars: 14.06 km/s
Range along the orbit of Mars: 12.39 to 15.90 km/s
```

In a script (angles in radians):

```python
from wmpl.Utils.PlanetEncounter import planetEntrySpeed

v_mean, v_min, v_max = planetEntrySpeed(1.58, 0.366, np.radians(23.5), planet='mars')
```

## How it works

A meteoroid can only hit a planet where its orbit crosses the orbital plane of the planet, at one of its nodes.
Orbits precess, so an orbit which has its node at the Earth now had or will have it at Mars at another time.
The speed there does not depend on the present direction of the node and of the perihelion, only on the
semi-major axis `a`, the eccentricity `e` and the inclination `i`.

For a planet on a circular orbit, the speed before the planet attracts the meteoroid follows from the
Tisserand parameter `T` of the orbit with respect to the planet, and its gravity adds the escape speed:

```
U = v_planet*sqrt(3 - T)
v = sqrt(U^2 + v_escape^2)
```

This is `v_mean`. The orbit of Mars has an eccentricity of 0.093, so Mars is between 1.38 and 1.67 AU from the
Sun, and the speed depends on where on this orbit they meet. `v_min` and `v_max` are the lowest and the highest
speed over all distances at which they can meet, with both of them moving towards or away from the Sun.

![Entry speeds of the meteorite falls at the Earth and at Mars](figures/PlanetEncounter_meteorites.png)

*Entry speeds at the Earth and at Mars for the meteorite falls with known orbits which reach the orbit of Mars. The
range along the orbit of Mars is typically +/- 2 km/s. A meteoroid from an orbit with a high inclination does not
become slow at Mars, as it crosses the plane of the planet at an angle.*

## Limits

- The orbit is taken as it is. The time in which it precesses to a node at the planet also changes `e` and `i`.
- The inclination has to be relative to the orbital plane of the planet. The plane of Mars is inclined to the
  ecliptic by 1.85 deg, which changes the speed by up to about 0.6 km/s if the inclination to the ecliptic is used.
- The rotation of the planet is not included (up to 0.24 km/s at the equator of Mars).
- The values are the speeds at 100 km. Use `ht` (`--ht`) for another height.

The tests in `wmpl/Utils/Tests/test_PlanetEncounter.py` compute orbits from geocentric radiants and speeds with the
orbit code of WMPL, and get the same speeds back within 0.03 km/s.
