var map = L.map('map').setView([22.5,78.9],5)

L.tileLayer(
'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png'
).addTo(map)

let markers={}

fetch("/cities-data")

.then(res=>res.json())

.then(data=>{

data.forEach(city=>{

let color="green"

if(city.risk=="Moderate") color="orange"

if(city.risk=="High") color="red"

let marker=L.circleMarker(

[20+Math.random()*10,75+Math.random()*10],
{radius:10,color:color,fillOpacity:0.7}

)

.addTo(map)

.bindPopup(
"<b>"+city.city+"</b><br>"+city.risk+"<br>"+city.prob+"%"
)

markers[city.city]=marker

let row=`
<tr onclick="zoomCity('${city.city}')">

<td>${city.city}</td>

<td>${city.temp}</td>

<td>${city.humidity}</td>

<td>${city.rainfall}</td>

<td>${city.risk}</td>

<td>

<div class="progress">

<div class="progress-bar bg-danger"
style="width:${city.prob}%">

${city.prob}%

</div>

</div>

</td>

</tr>
`

document.getElementById("cityTable").innerHTML+=row

})

})

function zoomCity(city){

let marker=markers[city]

map.setView(marker.getLatLng(),7)

marker.openPopup()

}