# VISIR-2 VesselClasses

This folder contains the object-oriented core of VISIR-2 Navi module.
The two top level classes are:

 - `MotorboatClass`
 - `SailboatClass`

The second level in the class hierarchy is composed by provider-level classes, that correspond to vessels's data providers. Four main providers can be identified:

 - `VISIR1`
 - `Bateau`
 - `UniZd`
 - `UniGe`

For each provider this two classes are defined:

 - `Motorboat<provider>Class`
 - `Sailboat<provider>Class`

The last level in the hierarchy is formed by the vessels' specific classes. Here's the structure of a class name in this level:

 - `<provider><ship_id>Class`
