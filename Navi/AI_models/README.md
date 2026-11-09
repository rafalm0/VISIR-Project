# VISIR-2 AI models

This folder contains one sub-folder for each neural network (NN) model saved.
NNs are, more specifically, pre-trained [Multi-Layer Perceptron Regressors](https://scikit-learn.org/stable/modules/neural_networks_supervised.html).

NNs have been trained using the same in/out variables' scaling and order.

### Input order

Input order are hardcoded in the motorboat's and sailboat's classes files `Navi/VesselClasses<Motorboat|Sailboat>Class.py`

<table>
<tbody>
<thead>
  <tr>
    <th>vessel class</th>
    <th>input order</th>
  </tr>
</thead>
<tr>
<td>sailboats</td>
<td>psi, Vw</td>
</tr>
<tr>
<td>motorboats</td>
<td>Hs, psi, EngLoad</td>
</tr>
</tbody>
</table>
    
### Scaler

Ranges used for scaling in/out values for neural network.

<table>
<thead>
  <tr>
    <th>variable name</th>
    <th>min, max</th>
    <th>unit</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>Hs<br></td>
    <td>0, 8</td>
    <td>m</td>
  </tr>
  <tr>
    <td>Vw</td>
    <td>0, 30</td>
    <td>kts</td>
  </tr>
  <tr>
    <td>EngLoad</td>
    <td>70, 100</td>
    <td>%</td>
  </tr>
  <tr>
    <td>psi<br></td>
    <td>0, 180</td>
    <td>deg</td>
  </tr>
  <tr>
    <td>cos_psi</td>
    <td>0, 1</td>
    <td></td>
  </tr>
  <tr>
    <td>CO2rate</td>
    <td>0, 3</td>
    <td>tonCO2/h (for coupled_UniZd only)</td>
  </tr>
  <tr>
    <td>STW</td>
    <td>0, 30</td>
    <td>kts</td>
  </tr>
  <tr>
    <td>leeway</td>
    <td>0, 1</td>
    <td>kts</td>
  </tr>
</tbody>
</table>

The scaler class and the ranges in the table above are defined in Utilita/LUTScalerClass.py