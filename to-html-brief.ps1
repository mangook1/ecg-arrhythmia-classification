$src = 'C:\Users\boywi\Desktop\文件集中地\毕设-心电心律失常分类\毕业设计选题依据与资料清单.docx'
$out = 'C:\Temp\brief.html'
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
$doc = $w.Documents.Open($src, $false, $true)
$doc.SaveAs2($out, 8)
$doc.Close(0)
$w.Quit()
Write-Output "HTML: $out"
