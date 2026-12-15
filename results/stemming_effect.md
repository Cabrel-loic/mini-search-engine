# Where stemming helped and hurt (BM25, change in average precision)

## Helped most

* **Query 205** (AP 0.040 -> 0.833, +0.793): has anyone investigated theoretically whether surface flexibility can stabilize a laminar boundary layer .
  * unstemmed terms: anyone investigated theoretically whether surface flexibility stabilize laminar boundary layer
  * stemmed terms: anyon investig theoret whether surfac flexibl stabil laminar boundari layer
* **Query 119** (AP 0.500 -> 1.000, +0.500): what is the effect of initial axisymmetric deviations from circularity on the non linear (large-deflection) load-deflection response of cylinders under hydrostatic pressure .
  * unstemmed terms: effect initial axisymmetric deviations circularity non linear large deflection load deflection response cylinders hydrostatic pressure
  * stemmed terms: effect initi axisymmetr deviat circular non linear larg deflect load deflect respons cylind hydrostat pressur
* **Query 81** (AP 0.367 -> 0.750, +0.383): what are wind-tunnel corrections for a two-dimensional aerofoil mounted off-centre in a tunnel .
  * unstemmed terms: wind tunnel corrections two dimensional aerofoil mounted centre tunnel
  * stemmed terms: wind tunnel correct two dimension aerofoil mount centr tunnel
* **Query 36** (AP 0.127 -> 0.503, +0.376): has anyone investigated relaxation effects on gaseous heat transfer to a suddenly heated wall .
  * unstemmed terms: anyone investigated relaxation effects gaseous heat transfer suddenly heated wall
  * stemmed terms: anyon investig relax effect gaseou heat transfer suddenli heat wall
* **Query 143** (AP 0.303 -> 0.667, +0.364): what general solutions for the stresses in pressurized shells of revolution are available .
  * unstemmed terms: general solutions stresses pressurized shells revolution available
  * stemmed terms: gener solut stress pressur shell revolut avail

## Hurt most

* **Query 144** (AP 0.625 -> 0.367, -0.258): can studies of pure membrane cylinders having no wall bending stiffness but maintaining their shape by virtue of internal pressure provide any insight into the behaviour of pressurized cylinders with finite wall stiffness .
  * unstemmed terms: studies pure membrane cylinders wall bending stiffness maintaining shape virtue internal pressure provide insight behaviour pressurized cylinders finite wall stiffness
  * stemmed terms: studi pure membran cylind wall bend stiff maintain shape virtu intern pressur provid insight behaviour pressur cylind finit wall stiff
* **Query 14** (AP 0.833 -> 0.591, -0.242): papers on shock-sound wave interaction .
  * unstemmed terms: papers shock sound wave interaction
  * stemmed terms: paper shock sound wave interact
* **Query 82** (AP 0.510 -> 0.318, -0.192): how do kuchemann's and multhopp's methods for calculating lift distributions on swept wings in subsonic flow compare with each other and with experiment .
  * unstemmed terms: kuchemann multhopp methods calculating lift distributions swept wings subsonic flow compare experiment
  * stemmed terms: kuchemann multhopp method calcul lift distribut swept wing subson flow compar experi
* **Query 141** (AP 0.326 -> 0.148, -0.178): what analytical solutions are available for stresses in edge-loaded shells of revolution .
  * unstemmed terms: analytical solutions available stresses edge loaded shells revolution
  * stemmed terms: analyt solut avail stress edg load shell revolut
* **Query 118** (AP 0.399 -> 0.225, -0.174): what are the aerodynamic interference effects on the fin lift and body lift of a fin-body combination .
  * unstemmed terms: aerodynamic interference effects fin lift body lift fin body combination
  * stemmed terms: aerodynam interfer effect fin lift bodi lift fin bodi combin

Overall: stemming improved 126 queries, hurt 92, left 7 unchanged.
