# VISIR-2 B-Spline models

This folder contains one sub-folder for each B-spline model saved.
Splines are, more specifically, fitted bivariate B-spline representation of a surface [[scipy docs link]](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.bisplrep.html#scipy.interpolate.bisplrep).

Splines have been trained using the same in/out variables' order. For each sailboat there are only two splines (STW and leeway), while for motorboat there's a fitted model for each engine load in input data. 

### Input order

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
<td>psi, Hs</td>
</tr>
</tbody>
</table>