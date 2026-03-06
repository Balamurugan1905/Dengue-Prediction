var map = L.map('mapContainer').setView([22.5,78.9],5);

L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png').addTo(map);


fetch("/get-risk")

.then(res=>res.json())

.then(data=>{

data.forEach(city=>{

let color="green";

if(city.risk=="High") color="red";
if(city.risk=="Moderate") color="orange";

L.circleMarker(
[city.lat,city.lon],
{radius:10,color:color,fillOpacity:0.8}
)
.addTo(map)
.bindPopup(
"<b>"+city.city+"</b><br>"+
"Temp: "+city.temperature+"°C<br>"+
"Risk: "+city.risk+"<br>"+
"Probability: "+(city.prob*100).toFixed(2)+"%"
);


let row = `
<tr>
<td>${city.city}</td>
<td>${city.temperature}</td>
<td>${city.humidity}</td>
<td>${city.rainfall}</td>
<td>${city.risk}</td>
<td>${(city.prob*100).toFixed(2)}%</td>
</tr>
`;

document.getElementById("cityTable").innerHTML+=row;

});

});



function predictCity(){

let city=document.getElementById("cityInput").value;

fetch("/predict-city?city="+city)

.then(res=>res.json())

.then(data=>{

if(data.error){
document.getElementById("result").innerHTML="City not found";
return;
}

document.getElementById("result").innerHTML=

"Risk probability for <b>"+data.city+
"</b>: "+(data.probability*100).toFixed(2)+"%";

});

}